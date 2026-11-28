# projects/targets/src/targets/deduplication/pipeline.py


from collections.abc import Mapping
from pathlib import Path

from protein_ensemble import Manifest

from targets.deduplication.clustering import MappedPocket, MemberInfo, cluster_pockets
from targets.deduplication.mapping import (
    DEFAULT_MIN_IDENTITY,
    ResidueKey,
    map_ensemble,
    map_residues,
    read_chain_records,
    require_coverage,
    residue_coverage,
    select_reference,
)
from targets.errors import DedupError
from targets.models import BindingSite, BindingSiteCluster, DedupParameters, ResidueRef


def _to_residue_key(ref: ResidueRef) -> ResidueKey:
    return ResidueKey(chain=ref.chain, resid=ref.resid, icode=ref.icode)


def _member_structure_path(manifest: Manifest, member_id: str) -> Path:
    local_path = manifest.structure_path(member_id)
    if not local_path.is_file():
        raise DedupError(
            f"Structure file not found for member {member_id!r}: {local_path}"
        )
    return local_path


def deduplicate_binding_sites_pipeline(
    ensemble_dir: Path,
    manifest: Manifest,
    binding_sites: list[BindingSite],
    parameters: DedupParameters,
    member_weights: Mapping[str, float] | None = None,
    min_identity: float = DEFAULT_MIN_IDENTITY,
) -> list[BindingSiteCluster]:
    if not binding_sites:
        raise DedupError("no binding sites to deduplicate")

    member_ids = sorted(manifest.members)
    records = [
        record
        for member_id in member_ids
        for record in read_chain_records(
            member_id, _member_structure_path(manifest, member_id)
        )
    ]

    reference = select_reference(records, min_identity=min_identity)
    mappings = map_ensemble(records, reference.sequence, min_identity=min_identity)

    sites_by_member: dict[str, list[BindingSite]] = {m: [] for m in member_ids}
    for site in binding_sites:
        if site.member_id not in sites_by_member:
            raise DedupError(
                f"binding site {site.site_id!r} references unknown member"
                f" {site.member_id!r}"
            )
        if site.pocket_score is None:
            raise DedupError(f"binding site {site.site_id!r} is missing pocket_score")
        sites_by_member[site.member_id].append(site)

    mapped_pockets: list[MappedPocket] = []
    for member_id, member_sites in sites_by_member.items():
        if not member_sites:
            continue
        member_mapping = mappings[member_id]
        per_site_mapped = [
            map_residues(
                member_mapping, (_to_residue_key(r) for r in site.lining_residues)
            )
            for site in member_sites
        ]
        coverage = residue_coverage(per_site_mapped)
        require_coverage(member_id, coverage, parameters.min_reference_coverage)

        for site, mapped in zip(member_sites, per_site_mapped, strict=True):
            if not mapped.indices:
                raise DedupError(
                    f"binding site {site.site_id!r} has no mapped residues"
                )
            mapped_pockets.append(
                MappedPocket(
                    site_id=site.site_id,
                    member_id=member_id,
                    residues=mapped.indices,
                    pocket_score=site.pocket_score,
                    center=site.center,
                )
            )

    default_weight = 1.0 / len(member_ids)
    members_info: dict[str, MemberInfo] = {}
    for member_id in member_ids:
        member = manifest.get_member(member_id)
        weight = (
            member_weights[member_id]
            if member_weights is not None
            else (getattr(member, "weight", None) or default_weight)
        )
        members_info[member_id] = MemberInfo(
            weight=weight,
            structure_hash=member.structure_hash,
        )

    return cluster_pockets(mapped_pockets, members_info, parameters)
