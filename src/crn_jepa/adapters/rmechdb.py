"""RMechDB elementary radical-step adapter."""

from __future__ import annotations

from typing import Any, Mapping

from .mechanism_common import (
    build_elementary_bundle,
    first_present,
    normalized_row,
    resolve_smirks_and_arrows,
)
from ..data.base import SourceBundle
from ..ids import stable_hash
from ..schema import Context, Domain, EvidenceKind


class RMechDBAdapter:
    source_id = "rmechdb"

    def __init__(
        self,
        *,
        source_version: str = "local_download",
        dataset_kind: str = "all",
    ) -> None:
        self.source_version = source_version
        self.dataset_kind = dataset_kind

    def normalize(
        self,
        record: Mapping[str, Any],
        *,
        split: str,
    ) -> SourceBundle:
        row = normalized_row(record)
        smirks, arrows = resolve_smirks_and_arrows(
            row,
            combined_aliases=("reaction", "smirks_and_arrows", "mechanism"),
        )
        record_id = first_present(
            row,
            ("reaction_id", "id", "record_id"),
        ) or stable_hash({"smirks": smirks, "arrows": arrows, "kind": self.dataset_kind}, prefix="rmech")
        initial_condition = first_present(
            row,
            ("initial_condition", "condition", "initial_energy"),
        )
        class3 = first_present(
            row,
            ("class_3", "class3", "category_3", "three_class"),
        )
        class7 = first_present(
            row,
            ("class_7", "class7", "category_7", "seven_class"),
        )
        source = first_present(row, ("source", "original_source", "reference"))

        context = Context(
            domain=Domain.RADICAL,
            metadata={
                "source": self.source_id,
                "initial_condition": initial_condition or None,
            },
        )
        return build_elementary_bundle(
            source_id=self.source_id,
            source_version=self.source_version,
            record_id=record_id,
            smirks=smirks,
            arrow_codes=arrows,
            split=split,
            context=context,
            evidence=EvidenceKind.EXPERT_CURATED,
            event_family=class7 or class3 or "radical_arrow_push",
            radical=True,
            metadata={
                "dataset_kind": self.dataset_kind,
                "initial_condition": initial_condition or None,
                "class_3": class3 or None,
                "class_7": class7 or None,
                "original_source": source or None,
            },
        )

    def audit_bundle(self, bundle: SourceBundle) -> tuple[str, ...]:
        warnings = []
        if len(bundle.events) != 1:
            warnings.append("RMechDB record should contain exactly one event")
        if bundle.events and any(
            move.electron_delta != 1
            for move in bundle.events[0].moves
        ):
            warnings.append("radical arrow move has non-unit electron delta")
        return tuple(warnings)
