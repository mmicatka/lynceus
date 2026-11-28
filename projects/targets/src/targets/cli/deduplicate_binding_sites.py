# projects/targets/src/targets/cli/deduplicate_binding_sites.py


import json
from pathlib import Path

import click
from lynceus_core.logging import get_lynceus_logger, wide_log
from protein_ensemble import Manifest

from targets.deduplication.pipeline import deduplicate_binding_sites_pipeline
from targets.errors import DedupError
from targets.models import DedupParameters, EnsembleBindingSites

logger = get_lynceus_logger()


@click.command("deduplicate_binding_sites")
@click.option(
    "--ensemble",
    "ensemble_path",
    required=True,
    type=click.Path(path_type=Path, file_okay=False, exists=True),
    help="Path to the input ensemble folder.",
)
@click.option(
    "--sites-file",
    "sites_file",
    default=None,
    type=click.Path(path_type=Path, dir_okay=False),
    help="Filtered binding sites JSON. Defaults to"
    " <ensemble>/binding_sites/binding_sites_filtered.json.",
)
@click.option(
    "--output",
    "output_path",
    default=None,
    type=click.Path(path_type=Path, dir_okay=False),
    help="Output JSON path. Defaults to"
    " <ensemble>/binding_sites/binding_sites_dedup.json.",
)
@click.option("--jaccard-threshold", default=0.5, show_default=True, type=float)
@click.option("--consensus-fraction", default=0.5, show_default=True, type=float)
@click.option("--containment-threshold", default=0.8, show_default=True, type=float)
@click.option("--min-reference-coverage", default=0.8, show_default=True, type=float)
@wide_log(logger)
def deduplicate_binding_sites(
    ensemble_path: Path,
    sites_file: Path | None,
    output_path: Path | None,
    jaccard_threshold: float,
    consensus_fraction: float,
    containment_threshold: float,
    min_reference_coverage: float,
) -> None:
    manifest_file = ensemble_path / "manifest.json"
    if not manifest_file.is_file():
        raise click.ClickException(f"Manifest not found at {manifest_file}")
    manifest = Manifest.load(ensemble_path)

    input_sites_path = sites_file or (
        ensemble_path / "binding_sites" / "binding_sites_filtered.json"
    )
    if not input_sites_path.is_file():
        raise click.ClickException(
            f"Filtered binding sites not found: {input_sites_path}"
        )

    ensemble_sites = EnsembleBindingSites.model_validate_json(
        input_sites_path.read_bytes()
    )

    try:
        params = DedupParameters(
            jaccard_threshold=jaccard_threshold,
            consensus_fraction=consensus_fraction,
            containment_threshold=containment_threshold,
            min_reference_coverage=min_reference_coverage,
        )
        clusters = deduplicate_binding_sites_pipeline(
            ensemble_dir=ensemble_path,
            manifest=manifest,
            binding_sites=ensemble_sites.binding_sites,
            parameters=params,
        )
    except (ValueError, DedupError) as exc:
        raise click.ClickException(str(exc)) from exc

    out = output_path or (ensemble_path / "binding_sites" / "binding_sites_dedup.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = [cluster.model_dump(mode="json") for cluster in clusters]
    out.write_text(json.dumps(payload, indent=2))

    logger.info(
        "Deduplicated binding sites", num_clusters=len(clusters), output=str(out)
    )
    click.echo(f"Wrote {len(clusters)} binding site clusters to {out}")
