# projects/targets/src/targets/deduplication/mapping.py


import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

import gemmi

from targets.errors import DedupError

FIRST_REFERENCE_INDEX = 1
DEFAULT_MIN_IDENTITY = 0.8
UNKNOWN_RESIDUE = "X"
ALIGNMENT_CACHE_SIZE = 4096

_CIGAR_OPERATION = re.compile(r"(\d+)([MID])")


class ResidueKey(NamedTuple):
    chain: str
    resid: int
    icode: str = ""


@dataclass(frozen=True)
class ChainRecord:
    member_id: str
    chain: str
    residues: tuple[ResidueKey, ...]
    sequence: str
    full_sequence: str | None = None

    def __post_init__(self) -> None:
        if not self.residues:
            raise DedupError(f"chain {self.member_id}:{self.chain} has no residues")
        if len(self.residues) != len(self.sequence):
            raise DedupError(
                f"chain {self.member_id}:{self.chain} has {len(self.residues)} "
                f"residues but a sequence of length {len(self.sequence)}"
            )

    @property
    def reference_sequence(self) -> str:
        return self.full_sequence or self.sequence


@dataclass(frozen=True)
class ReferenceChoice:
    member_id: str
    chain: str
    sequence: str


@dataclass(frozen=True)
class Alignment:
    pairs: tuple[tuple[int, int], ...]
    matches: int
    query_length: int

    @property
    def identity(self) -> float:
        return self.matches / self.query_length if self.query_length else 0.0


@dataclass(frozen=True)
class MemberMapping:
    member_id: str
    indices: Mapping[ResidueKey, int]
    skipped_chains: Mapping[str, float]


@dataclass(frozen=True)
class MappedResidues:
    indices: frozenset[int]
    unmapped: tuple[ResidueKey, ...]
    total: int


@lru_cache(maxsize=ALIGNMENT_CACHE_SIZE)
def align_sequences(query: str, target: str) -> Alignment:
    if not query or not target:
        raise DedupError("cannot align an empty sequence")

    result = gemmi.align_string_sequences(
        list(query), list(target), [], gemmi.AlignmentScoring()
    )

    pairs: list[tuple[int, int]] = []
    query_index = target_index = 0
    for length_text, operation in _CIGAR_OPERATION.findall(result.cigar_str()):
        length = int(length_text)
        if operation == "M":
            pairs.extend(
                (query_index + offset, target_index + offset)
                for offset in range(length)
            )
            query_index += length
            target_index += length
        elif operation == "I":
            query_index += length
        else:
            target_index += length

    matches = sum(query[_q] == target[_t] for _q, _t in pairs)
    return Alignment(pairs=tuple(pairs), matches=matches, query_length=len(query))


def _supporting_members(
    candidate: str, records: Sequence[ChainRecord], min_identity: float
) -> int:
    return len(
        {
            record.member_id
            for record in records
            if align_sequences(record.sequence, candidate).identity >= min_identity
        }
    )


def select_reference(
    records: Sequence[ChainRecord], min_identity: float = DEFAULT_MIN_IDENTITY
) -> ReferenceChoice:
    if not records:
        raise DedupError("no polymer chains found in the ensemble")

    ordered = sorted(records, key=lambda record: (record.member_id, record.chain))
    candidates = {record.reference_sequence for record in ordered}
    support = {
        candidate: _supporting_members(candidate, ordered, min_identity)
        for candidate in candidates
    }
    best = min(
        candidates,
        key=lambda candidate: (-support[candidate], -len(candidate), candidate),
    )
    source = next(record for record in ordered if record.reference_sequence == best)
    return ReferenceChoice(
        member_id=source.member_id, chain=source.chain, sequence=best
    )


def _map_member(
    member_id: str,
    records: Sequence[ChainRecord],
    reference_sequence: str,
    min_identity: float,
) -> MemberMapping:
    indices: dict[ResidueKey, int] = {}
    skipped: dict[str, float] = {}

    for record in sorted(records, key=lambda record: record.chain):
        alignment = align_sequences(record.sequence, reference_sequence)
        if alignment.identity < min_identity:
            skipped[record.chain] = alignment.identity
            continue
        for query_index, target_index in alignment.pairs:
            indices[record.residues[query_index]] = target_index + FIRST_REFERENCE_INDEX

    return MemberMapping(member_id=member_id, indices=indices, skipped_chains=skipped)


def map_ensemble(
    records: Sequence[ChainRecord],
    reference_sequence: str,
    min_identity: float = DEFAULT_MIN_IDENTITY,
) -> dict[str, MemberMapping]:
    by_member: dict[str, list[ChainRecord]] = {}
    for record in records:
        by_member.setdefault(record.member_id, []).append(record)

    return {
        member_id: _map_member(
            member_id, member_records, reference_sequence, min_identity
        )
        for member_id, member_records in sorted(by_member.items())
    }


def map_residues(
    mapping: MemberMapping, residues: Iterable[ResidueKey]
) -> MappedResidues:
    keys = tuple(residues)
    unmapped = tuple(key for key in keys if key not in mapping.indices)
    indices = frozenset(mapping.indices[key] for key in keys if key in mapping.indices)
    return MappedResidues(indices=indices, unmapped=unmapped, total=len(keys))


def residue_coverage(results: Iterable[MappedResidues]) -> float:
    collected = tuple(results)
    total = sum(result.total for result in collected)
    if total == 0:
        raise DedupError("no lining residues available to compute mapping coverage")
    unmapped = sum(len(result.unmapped) for result in collected)
    return (total - unmapped) / total


def require_coverage(member_id: str, coverage: float, minimum: float) -> None:
    if coverage < minimum:
        raise DedupError(
            f"member {member_id!r}: only {coverage:.1%} of lining residues map to "
            f"the reference numbering, below the required {minimum:.1%}"
        )


def _one_letter(residue_name: str) -> str:
    tabulated = gemmi.find_tabulated_residue(residue_name)
    if tabulated is None or not tabulated.is_amino_acid():
        return UNKNOWN_RESIDUE
    return tabulated.one_letter_code.upper()


def _residue_key(chain_name: str, residue: gemmi.Residue) -> ResidueKey:
    if residue.seqid.num is None:
        raise DedupError(
            f"residue {residue.name!r} in chain {chain_name!r} has no sequence number"
        )
    return ResidueKey(chain_name, residue.seqid.num, residue.seqid.icode.strip())


def _full_sequence(
    structure: gemmi.Structure, polymer: gemmi.ResidueSpan
) -> str | None:
    entity = structure.get_entity_of(polymer)
    if entity is None or not entity.full_sequence:
        return None
    return "".join(_one_letter(name.split(",")[0]) for name in entity.full_sequence)


def chain_records(member_id: str, structure: gemmi.Structure) -> list[ChainRecord]:
    structure.setup_entities()
    if len(structure) == 0:
        raise DedupError(f"member {member_id!r} has no models")

    records: list[ChainRecord] = []
    for chain in structure[0]:
        polymer = chain.get_polymer()
        if len(polymer) == 0:
            continue
        if polymer.check_polymer_type() != gemmi.PolymerType.PeptideL:
            continue
        records.append(
            ChainRecord(
                member_id=member_id,
                chain=chain.name,
                residues=tuple(
                    _residue_key(chain.name, residue) for residue in polymer
                ),
                sequence="".join(_one_letter(residue.name) for residue in polymer),
                full_sequence=_full_sequence(structure, polymer),
            )
        )
    return records


def read_chain_records(member_id: str, structure_path: Path) -> list[ChainRecord]:
    return chain_records(member_id, gemmi.read_structure(str(structure_path)))
