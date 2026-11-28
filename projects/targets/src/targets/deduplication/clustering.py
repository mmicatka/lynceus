# projects/targets/src/targets/deduplication/clustering.py


import json
import math
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from blake3 import blake3
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

from targets.errors import DedupError
from targets.models import (
    BindingSiteCluster,
    ClusterMember,
    DedupParameters,
    Point3,
)

SITE_ID_PREFIX = "site_"
SITE_ID_HEX_LENGTH = 12
FLOAT_TOLERANCE = 1e-9


@dataclass(frozen=True)
class MappedPocket:
    site_id: str
    member_id: str
    residues: frozenset[int]
    pocket_score: float
    center: Point3


@dataclass(frozen=True)
class MemberInfo:
    weight: float
    structure_hash: str


@dataclass(frozen=True)
class _ClusterDraft:
    site_id: str
    pockets: tuple[MappedPocket, ...]
    consensus: frozenset[int]
    union: frozenset[int]
    weight: float


def _duplicates(values: Sequence[str]) -> list[str]:
    return sorted(value for value, count in Counter(values).items() if count > 1)


def _validate_inputs(
    pockets: Sequence[MappedPocket], members: Mapping[str, MemberInfo]
) -> None:
    if not pockets:
        raise DedupError("no pockets to cluster")

    duplicated = _duplicates([pocket.site_id for pocket in pockets])
    if duplicated:
        raise DedupError(f"duplicate pocket site ids: {duplicated}")

    empty = sorted(pocket.site_id for pocket in pockets if not pocket.residues)
    if empty:
        raise DedupError(f"pockets with no mapped residues: {empty}")

    unknown = sorted({pocket.member_id for pocket in pockets} - members.keys())
    if unknown:
        raise DedupError(
            f"pockets reference members missing from the ensemble: {unknown}"
        )


def _jaccard_distances(residue_sets: Sequence[frozenset[int]]) -> np.ndarray:
    universe = sorted(set().union(*residue_sets))
    column = {residue: index for index, residue in enumerate(universe)}

    membership = np.zeros((len(residue_sets), len(universe)), dtype=np.float64)
    for row, residues in enumerate(residue_sets):
        membership[row, [column[residue] for residue in residues]] = 1.0

    intersection = membership @ membership.T
    sizes = membership.sum(axis=1)
    union = sizes[:, None] + sizes[None, :] - intersection

    distances = 1.0 - intersection / union
    np.fill_diagonal(distances, 0.0)
    return distances


def _cluster_labels(distances: np.ndarray, max_distance: float) -> np.ndarray:
    if len(distances) == 1:
        return np.ones(1, dtype=int)

    tree = linkage(squareform(distances, checks=False), method="average")
    return fcluster(tree, t=max_distance + FLOAT_TOLERANCE, criterion="distance")


def _group_by_label(
    pockets: Sequence[MappedPocket], labels: np.ndarray
) -> list[list[MappedPocket]]:
    groups: dict[int, list[MappedPocket]] = {}
    for pocket, label in zip(pockets, labels, strict=True):
        groups.setdefault(int(label), []).append(pocket)
    return list(groups.values())


def _selection_key(pocket: MappedPocket) -> tuple[float, str]:
    return (-pocket.pocket_score, pocket.site_id)


def _best_pocket_per_member(
    pockets: Sequence[MappedPocket],
) -> tuple[MappedPocket, ...]:
    by_member: dict[str, list[MappedPocket]] = {}
    for pocket in pockets:
        by_member.setdefault(pocket.member_id, []).append(pocket)

    return tuple(
        min(candidates, key=_selection_key)
        for _, candidates in sorted(by_member.items())
    )


def _minimum_count(total: int, fraction: float) -> int:
    return max(1, math.ceil(fraction * total - FLOAT_TOLERANCE))


def _consensus_residues(
    pockets: Sequence[MappedPocket], fraction: float
) -> frozenset[int]:
    counts = Counter(residue for pocket in pockets for residue in pocket.residues)
    minimum = _minimum_count(len(pockets), fraction)
    consensus = frozenset(
        residue for residue, count in counts.items() if count >= minimum
    )
    if not consensus:
        members = [pocket.member_id for pocket in pockets]
        raise DedupError(
            f"empty consensus residue set for members {members} "
            f"at consensus_fraction={fraction}"
        )
    return consensus


def _make_site_id(
    consensus: frozenset[int],
    pockets: Sequence[MappedPocket],
    members: Mapping[str, MemberInfo],
) -> str:
    payload = {
        "residues": sorted(consensus),
        "members": [
            [pocket.member_id, members[pocket.member_id].structure_hash]
            for pocket in pockets
        ],
    }
    encoded = json.dumps(payload, separators=(",", ":")).encode()
    return f"{SITE_ID_PREFIX}{blake3(encoded).hexdigest()[:SITE_ID_HEX_LENGTH]}"


def _draft_cluster(
    group: Sequence[MappedPocket],
    members: Mapping[str, MemberInfo],
    parameters: DedupParameters,
) -> _ClusterDraft:
    selected = _best_pocket_per_member(group)
    consensus = _consensus_residues(selected, parameters.consensus_fraction)
    return _ClusterDraft(
        site_id=_make_site_id(consensus, selected, members),
        pockets=selected,
        consensus=consensus,
        union=frozenset().union(*(pocket.residues for pocket in selected)),
        weight=math.fsum(members[pocket.member_id].weight for pocket in selected),
    )


def _require_unique_site_ids(drafts: Sequence[_ClusterDraft]) -> None:
    duplicated = _duplicates([draft.site_id for draft in drafts])
    if duplicated:
        raise DedupError(f"distinct clusters produced the same site id: {duplicated}")


def _overlap_coefficient(first: frozenset[int], second: frozenset[int]) -> float:
    return len(first & second) / min(len(first), len(second))


def _containment_relations(
    drafts: Sequence[_ClusterDraft], threshold: float
) -> tuple[dict[str, list[str]], dict[str, list[str]]]:
    contains: dict[str, list[str]] = {draft.site_id: [] for draft in drafts}
    contained_by: dict[str, list[str]] = {draft.site_id: [] for draft in drafts}

    for larger in drafts:
        for smaller in drafts:
            if len(larger.consensus) <= len(smaller.consensus):
                continue
            overlap = _overlap_coefficient(larger.consensus, smaller.consensus)
            if overlap >= threshold - FLOAT_TOLERANCE:
                contains[larger.site_id].append(smaller.site_id)
                contained_by[smaller.site_id].append(larger.site_id)

    for relation in (contains, contained_by):
        for site_ids in relation.values():
            site_ids.sort()
    return contains, contained_by


def _to_cluster(
    draft: _ClusterDraft,
    members: Mapping[str, MemberInfo],
    contains: Mapping[str, list[str]],
    contained_by: Mapping[str, list[str]],
) -> BindingSiteCluster:
    return BindingSiteCluster(
        site_id=draft.site_id,
        members=[
            ClusterMember(
                member_id=pocket.member_id,
                source_site_id=pocket.site_id,
                center=pocket.center,
                pocket_score=pocket.pocket_score,
                weight=members[pocket.member_id].weight,
            )
            for pocket in draft.pockets
        ],
        consensus_residues=sorted(draft.consensus),
        union_residues=sorted(draft.union),
        ensemble_weight=draft.weight,
        contains=contains[draft.site_id],
        contained_by=contained_by[draft.site_id],
    )


def cluster_pockets(
    pockets: Sequence[MappedPocket],
    members: Mapping[str, MemberInfo],
    parameters: DedupParameters,
) -> list[BindingSiteCluster]:
    _validate_inputs(pockets, members)

    ordered = sorted(pockets, key=lambda pocket: (pocket.member_id, pocket.site_id))
    distances = _jaccard_distances([pocket.residues for pocket in ordered])
    labels = _cluster_labels(distances, 1.0 - parameters.jaccard_threshold)

    drafts = [
        _draft_cluster(group, members, parameters)
        for group in _group_by_label(ordered, labels)
    ]
    _require_unique_site_ids(drafts)

    contains, contained_by = _containment_relations(
        drafts, parameters.containment_threshold
    )
    clusters = [_to_cluster(draft, members, contains, contained_by) for draft in drafts]
    return sorted(clusters, key=lambda cluster: cluster.site_id)
