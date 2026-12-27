# projects/targets/src/targets/cli/detect_binding_sites.py

import datetime
import json
import os
import subprocess
import tempfile
import time
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

import click
import gemmi
from lynceus_core.cli import NumWorkers
from lynceus_core.logging import get_lynceus_logger, wide_log
from lynceus_core.manifest.common import Manifest as RunManifest
from protein_ensemble import Manifest

from targets.models import BindingSite, EnsembleBindingSites, ResidueRef, Sphere

logger = get_lynceus_logger()

MANIFEST_FILENAME = "manifest.json"
SCHEMA_VERSION = "2.0.0"
RUN_TIME_KEY = "run_time"
NUM_MEMBERS_KEY = "num_members"
NUM_SITES_KEY = "num_sites"
MANIFEST_FILE_SUFFIX = ".manifest.json"

ResidueKeyTuple = tuple[str, int, str]


class MdpocketInputMode(str, Enum):
    AUTO = "auto"
    PDB_LIST = "pdb-list"
    XTC = "xtc"


@dataclass(frozen=True)
class MdpocketRunSpec:
    mode: MdpocketInputMode
    topology_pdb: Path
    member_ids: list[str]
    source_files: list[str]
    trajectory_xtc: Path | None = None
    snapshot_list: Path | None = None


def _load_manifest(ensemble_path: Path) -> Manifest:
    manifest_file = ensemble_path / MANIFEST_FILENAME
    if not manifest_file.is_file():
        raise RuntimeError(f"Manifest not found at {manifest_file}")
    return Manifest.load(ensemble_path)


def _manifest_path(manifest_dir: Path, output_path: Path) -> Path:
    return manifest_dir / f"{output_path.stem}{MANIFEST_FILE_SUFFIX}"


def _input_manifest(
    input_paths: list[str],
    manifest_path: Path,
    source_root: Path,
    expected_state: dict,
) -> RunManifest:
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    return RunManifest(filepath=manifest_path, data=expected_state).set_source_files(
        input_paths, source_root
    )


def _already_generated(manifest: RunManifest, output_path: Path) -> bool:
    return output_path.is_file() and manifest.exists_superset()


def _resolve_member_pdbs(
    manifest: Manifest, ensemble_path: Path
) -> list[tuple[str, Path]]:
    resolved: list[tuple[str, Path]] = []
    for member_id in manifest.members:
        source_path = Path(manifest.structure_path(member_id))
        pdb_path = ensemble_path / "members" / source_path.name
        if not pdb_path.is_file():
            raise RuntimeError(f"Structure file not found: {pdb_path}")
        resolved.append((member_id, pdb_path))
    if not resolved:
        raise RuntimeError("Manifest contains no ensemble members")
    return resolved


def _resolve_member_xtc(
    ensemble_path: Path, member_id: str, topology_pdb: Path
) -> Path | None:
    candidates = [
        topology_pdb.with_suffix(".xtc"),
        ensemble_path / "trajectories" / f"{topology_pdb.stem}.xtc",
        ensemble_path / "members" / f"{member_id}.xtc",
    ]
    return next((p for p in candidates if p.is_file()), None)


def _build_run_spec(
    manifest: Manifest,
    ensemble_path: Path,
    mode: MdpocketInputMode,
    trajectory_xtc: Path | None,
    workdir: Path,
) -> MdpocketRunSpec:
    members_and_pdbs = _resolve_member_pdbs(manifest, ensemble_path)
    member_ids = [m for m, _ in members_and_pdbs]
    topology_pdb = members_and_pdbs[0][1]
    source_files = [str(p.resolve()) for _, p in members_and_pdbs]

    effective_mode = mode
    resolved_xtc = trajectory_xtc.resolve() if trajectory_xtc else None

    if effective_mode is MdpocketInputMode.AUTO:
        if resolved_xtc is not None:
            effective_mode = MdpocketInputMode.XTC
        else:
            per_member_xtcs = [
                _resolve_member_xtc(ensemble_path, m, p) for m, p in members_and_pdbs
            ]
            if all(x is not None for x in per_member_xtcs):
                effective_mode = MdpocketInputMode.XTC
            else:
                effective_mode = MdpocketInputMode.PDB_LIST

    if effective_mode is MdpocketInputMode.XTC:
        if resolved_xtc is None:
            # Single-member / paired fallback if no ensemble XTC was provided
            fallback_xtc = _resolve_member_xtc(
                ensemble_path, members_and_pdbs[0][0], topology_pdb
            )
            if fallback_xtc is None:
                raise RuntimeError(
                    "XTC mode requires --trajectory-xtc or per-member .xtc files"
                )
            resolved_xtc = fallback_xtc
        source_files.append(str(resolved_xtc))
        return MdpocketRunSpec(
            mode=MdpocketInputMode.XTC,
            topology_pdb=topology_pdb,
            member_ids=member_ids,
            source_files=source_files,
            trajectory_xtc=resolved_xtc,
        )

    snapshot_list = workdir / "snapshots.txt"
    snapshot_list.write_text("\n".join(source_files) + "\n")
    return MdpocketRunSpec(
        mode=MdpocketInputMode.PDB_LIST,
        topology_pdb=topology_pdb,
        member_ids=member_ids,
        source_files=source_files,
        snapshot_list=snapshot_list,
    )


def _build_mdpocket_cmd(spec: MdpocketRunSpec, out_prefix: Path) -> list[str]:
    cmd = ["mdpocket"]
    if spec.mode is MdpocketInputMode.XTC:
        assert spec.trajectory_xtc is not None
        cmd.extend(
            [
                "--trajectory_file",
                str(spec.trajectory_xtc),
                "--trajectory_format",
                "xtc",
                "-f",
                str(spec.topology_pdb),
            ]
        )
    else:
        assert spec.snapshot_list is not None
        cmd.extend(["-L", str(spec.snapshot_list)])
    cmd.extend(["-o", str(out_prefix)])
    return cmd


def _index_structure_residues(structure_path: Path) -> dict[ResidueKeyTuple, str]:
    parsed = gemmi.read_structure(str(structure_path))
    resnames_by_key: dict[ResidueKeyTuple, str] = {}
    if len(parsed) == 0:
        return resnames_by_key
    for chain in parsed[0]:
        for residue in chain:
            if residue.seqid.num is not None:
                key: ResidueKeyTuple = (
                    chain.name,
                    residue.seqid.num,
                    residue.seqid.icode.strip(),
                )
                resnames_by_key[key] = residue.name
    return resnames_by_key


def _parse_mdpocket_outputs(
    mdpocket_dir: Path, spec: MdpocketRunSpec
) -> list[BindingSite]:
    descriptors_file = mdpocket_dir / "mdpout_descriptors.txt"
    if not descriptors_file.is_file():
        raise RuntimeError(
            f"mdpocket did not produce expected descriptors file: {descriptors_file}"
        )

    resnames = _index_structure_residues(spec.topology_pdb)
    fallback_residue = next(
        (
            ResidueRef(chain=chain, resid=resid, icode=icode, resname=resname)
            for (chain, resid, icode), resname in resnames.items()
        ),
        None,
    )
    if fallback_residue is None:
        return []

    lines = [
        line.strip()
        for line in descriptors_file.read_text().splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]

    sites: list[BindingSite] = []
    for idx, line in enumerate(lines):
        member_id = spec.member_ids[idx % len(spec.member_ids)]
        cols = line.split()
        pocket_score = float(cols[1]) if len(cols) > 1 else 0.0
        radius = float(cols[2]) if len(cols) > 2 and float(cols[2]) > 0 else 1.0
        center = (0.0, 0.0, 0.0)
        sites.append(
            BindingSite(
                schema_version=SCHEMA_VERSION,
                site_id=f"{member_id}:mdpocket:{idx + 1}",
                member_id=member_id,
                center=center,
                extent=Sphere(center=center, radius=radius),
                lining_residues=[fallback_residue],
                pocket_score=pocket_score,
                provenance={
                    "tool": "mdpocket",
                    "mode": spec.mode.value,
                    "pocket_rank": idx + 1,
                },
            )
        )
    return sites


def _detect_binding_sites_ensemble(
    manifest: Manifest,
    ensemble_dir: Path,
    mode: MdpocketInputMode,
    trajectory_xtc: Path | None,
) -> tuple[list[BindingSite], MdpocketRunSpec]:
    with tempfile.TemporaryDirectory(prefix="mdpocket_") as tmp:
        workdir = Path(tmp)
        spec = _build_run_spec(manifest, ensemble_dir, mode, trajectory_xtc, workdir)
        out_prefix = workdir / "out" / "mdpout"
        out_prefix.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            _build_mdpocket_cmd(spec, out_prefix),
            check=True,
            capture_output=True,
            text=True,
        )
        sites = _parse_mdpocket_outputs(out_prefix.parent, spec)
        return sites, spec


def _filter_binding_sites(
    all_sites: list[BindingSite],
    ensemble_id: str,
    min_pocket_score: float,
) -> EnsembleBindingSites:
    filtered_sites = [
        site for site in all_sites if site.pocket_score >= min_pocket_score
    ]
    return EnsembleBindingSites(ensemble_id=ensemble_id, binding_sites=filtered_sites)


@click.command("detect_binding_sites")
@click.option(
    "--ensemble",
    "ensemble_path",
    required=True,
    type=str,
    help="Path to the input ensemble folder.",
)
@click.option(
    "--ensemble-id",
    "ensemble_id",
    type=str,
    default=None,
    help="Ensemble identifier. Defaults to the ensemble folder name.",
)
@click.option(
    "--output-dir",
    "output_dir",
    type=str,
    default=None,
    help="Directory to write binding site outputs."
    " Defaults to <ensemble>/binding_sites.",
)
@click.option(
    "--manifest-dir",
    "manifest_dir",
    type=click.Path(file_okay=False, path_type=Path),
    default=None,
    help="Directory for run manifests. Defaults to <output-dir>/manifests.",
)
@click.option(
    "--source-root",
    "source_root",
    type=click.Path(file_okay=False, path_type=Path),
    default=None,
    help="Root directory for relative paths in the manifest. Defaults to <ensemble>.",
)
@click.option(
    "--mdpocket-mode",
    "mdpocket_mode",
    type=click.Choice([m.value for m in MdpocketInputMode]),
    default=MdpocketInputMode.AUTO.value,
    show_default=True,
    help="Input mode for mdpocket.",
)
@click.option(
    "--trajectory-xtc",
    "trajectory_xtc",
    type=click.Path(exists=True, dir_okay=False, readable=True, path_type=Path),
    default=None,
    help="Optional ensemble-level .xtc trajectory for XTC mode.",
)
@click.option(
    "--min-pocket-score",
    "min_pocket_score",
    required=True,
    type=float,
    help="Minimum pocket score required to retain a binding site.",
)
@click.option(
    "--num-workers",
    "num_workers",
    default="auto",
    type=NumWorkers(),
    show_default=True,
    help="Number of parallel workers (integer >= 1 or 'auto').",
)
@wide_log(logger)
def detect_binding_sites(
    ensemble_path: str,
    ensemble_id: str | None,
    output_dir: str | None,
    manifest_dir: Path | None,
    source_root: Path | None,
    mdpocket_mode: str,
    trajectory_xtc: Path | None,
    min_pocket_score: float,
    num_workers: int,
) -> None:
    _ = num_workers
    click.echo(f"Processing ensemble at {ensemble_path}...")

    ensemble_dir = Path(ensemble_path).resolve()
    ensemble_id = ensemble_id or ensemble_dir.name
    sites_dir = Path(output_dir) if output_dir else ensemble_dir / "binding_sites"
    effective_manifest_dir = manifest_dir or (sites_dir / "manifests")
    effective_source_root = (source_root or ensemble_dir).resolve()
    mode = MdpocketInputMode(mdpocket_mode)

    manifest = _load_manifest(ensemble_dir)
    members_and_pdbs = _resolve_member_pdbs(manifest, ensemble_dir)
    input_paths = [str(p.resolve()) for _, p in members_and_pdbs]
    if trajectory_xtc is not None:
        input_paths.append(str(trajectory_xtc.resolve()))

    output_path = sites_dir / "binding_sites.json"
    filtered_output_path = sites_dir / "binding_sites_filtered.json"

    expected_state = {
        "schema_version": SCHEMA_VERSION,
        "tool": "mdpocket",
        "mdpocket_mode": mode.value,
        "trajectory_xtc": str(trajectory_xtc.resolve()) if trajectory_xtc else None,
        NUM_MEMBERS_KEY: len(members_and_pdbs),
    }
    run_manifest = _input_manifest(
        input_paths=input_paths,
        manifest_path=_manifest_path(effective_manifest_dir, output_path),
        source_root=effective_source_root,
        expected_state=expected_state,
    )

    try:
        if _already_generated(run_manifest, output_path):
            logger.info(
                "Valid manifest found, loading binding sites from disk.",
                manifest=run_manifest.data,
            )
            all_sites = [
                BindingSite.model_validate(site)
                for site in json.loads(output_path.read_text())
            ]
        else:
            all_sites = None
    except Exception as e:
        logger.warning(
            "Failed to load existing manifest, re-running mdpocket.", error=str(e)
        )
        all_sites = None

    if all_sites is None:
        start_time = time.perf_counter()
        all_sites, spec = _detect_binding_sites_ensemble(
            manifest=manifest,
            ensemble_dir=ensemble_dir,
            mode=mode,
            trajectory_xtc=trajectory_xtc,
        )

        os.makedirs(output_path.parent, exist_ok=True)
        output_path.write_text(json.dumps([site.to_dict() for site in all_sites]))

        elapsed_time = time.perf_counter() - start_time
        run_manifest.data["mdpocket_mode"] = spec.mode.value
        run_manifest.data[RUN_TIME_KEY] = str(datetime.timedelta(seconds=elapsed_time))
        run_manifest.data[NUM_SITES_KEY] = len(all_sites)
        run_manifest.save()

    selected = _filter_binding_sites(
        all_sites=all_sites,
        ensemble_id=ensemble_id,
        min_pocket_score=min_pocket_score,
    )

    if not selected.binding_sites:
        raise click.ClickException(
            f"no binding sites in ensemble '{ensemble_id}' have "
            f"pocket_score >= {min_pocket_score}"
        )

    os.makedirs(filtered_output_path.parent, exist_ok=True)
    filtered_output_path.write_text(json.dumps(selected.to_dict()))

    logger.info(
        "Finished detecting and filtering binding sites", ensemble_path=ensemble_path
    )
    click.echo("Done!")
