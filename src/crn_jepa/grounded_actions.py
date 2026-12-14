"""Private-handle grounded action views for direct electron-flow decoding.

Atom-map integers are runtime lookup handles only. They are never embedded or
treated as semantic features by the model.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Protocol, Sequence


@dataclass(frozen=True, order=True)
class GroundedContainer:
    kind: str
    atom_maps: tuple[int, ...]

    def __post_init__(self) -> None:
        kind = self.kind.upper().replace("LONE_PAIR", "LP")
        atoms = tuple(int(x) for x in self.atom_maps)
        if kind in {"BOND", "RADICAL_PAIR"}:
            atoms = tuple(sorted(atoms))
        expected = 2 if kind in {"BOND", "RADICAL_PAIR"} else 1
        if kind not in {"LP", "ATOM", "BOND", "RADICAL_PAIR"}:
            raise ValueError(f"unsupported grounded container kind: {kind}")
        if len(atoms) != expected or any(value <= 0 for value in atoms):
            raise ValueError(f"invalid grounded container: {kind} {atoms}")
        object.__setattr__(self, "kind", kind)
        object.__setattr__(self, "atom_maps", atoms)

    @classmethod
    def from_raw(cls, value: Mapping, *, role: str) -> "GroundedContainer":
        kind = str(
            value.get("kind")
            or value.get("type")
            or ("LP" if role == "source" else "ATOM")
        )
        atoms = value.get("atoms") or value.get("atom_maps") or value.get("map")
        if isinstance(atoms, int):
            atoms = [atoms]
        return cls(kind=kind, atom_maps=tuple(atoms or ()))

    def to_raw(self) -> dict:
        return {
            "kind": self.kind,
            "atoms": list(self.atom_maps),
            "id": f"{self.kind}:" + ",".join(map(str, self.atom_maps)),
        }


@dataclass(frozen=True)
class GroundedMove:
    source: GroundedContainer
    sink: GroundedContainer
    electrons: int = 2

    def __post_init__(self) -> None:
        if self.electrons != 2:
            raise ValueError("grounded FLOW v1 supports two-electron moves only")

    @classmethod
    def from_raw(cls, value: Mapping) -> "GroundedMove":
        if value.get("mode") == "BE_DELTA":
            raise ValueError("BE_DELTA is not a FLOW move")
        return cls(
            source=GroundedContainer.from_raw(value["source"], role="source"),
            sink=GroundedContainer.from_raw(value["sink"], role="sink"),
            electrons=int(value.get("electrons") or 2),
        )

    def to_raw(self) -> dict:
        return {
            "source": self.source.to_raw(),
            "sink": self.sink.to_raw(),
            "electrons": self.electrons,
        }

    def key(self) -> tuple:
        return (
            self.source.kind,
            self.source.atom_maps,
            self.sink.kind,
            self.sink.atom_maps,
            self.electrons,
        )


def canonicalize_lp_atom_move(move: GroundedMove) -> GroundedMove:
    """Express an LP-to-atom annotation in the executor's LP-to-bond form.

    This pure label transformation needs no source ID, product, or molecular
    state. Candidate inventories must still be built from the current state.
    """
    if move.source.kind != "LP" or move.sink.kind != "ATOM":
        return move
    donor = move.source.atom_maps[0]
    acceptor = move.sink.atom_maps[0]
    if donor == acceptor:
        raise ValueError("LP donor and atom sink must be different atoms")
    return GroundedMove(
        source=move.source,
        sink=GroundedContainer("BOND", (donor, acceptor)),
        electrons=move.electrons,
    )


class GroundedInventory(Protocol):
    @property
    def sources(self) -> Sequence[GroundedContainer]:
        ...

    def compatible_sinks(
        self,
        source: GroundedContainer,
    ) -> Sequence[GroundedContainer]:
        ...


class MechETGroundedInventory:
    """Lazy wrapper around MechET MoveInventory.

    It preserves the factorized source -> compatible sink interface and avoids
    enumerating the full Cartesian product of primitive moves.
    """

    def __init__(self, mapped_smiles: str) -> None:
        try:
            from mechet.forward_expert import ElectronContainer
            from mechet.transactional_event_space import MoveInventory
        except ImportError as exc:  # pragma: no cover - optional lineage
            raise ImportError(
                "MechETGroundedInventory requires MechET on PYTHONPATH"
            ) from exc
        self._container_cls = ElectronContainer
        self._inventory = MoveInventory.from_state(mapped_smiles)
        self._sources = tuple(
            GroundedContainer(item.kind, tuple(item.atoms))
            for item in self._inventory.sources
        )

    @property
    def sources(self) -> tuple[GroundedContainer, ...]:
        return self._sources

    def _native(self, value: GroundedContainer):
        return self._container_cls(value.kind, value.atom_maps)

    def compatible_sinks(
        self,
        source: GroundedContainer,
    ) -> tuple[GroundedContainer, ...]:
        return tuple(
            GroundedContainer(item.kind, tuple(item.atoms))
            for item in self._inventory.compatible_sinks(self._native(source))
        )


def unordered_event_key(moves: Sequence[GroundedMove]) -> tuple:
    return tuple(sorted(move.key() for move in moves))
