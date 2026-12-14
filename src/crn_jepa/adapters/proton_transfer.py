"""Plausible proton-transfer elementary-step adapter.

The 51M proton-transfer corpus is treated as enumerated/plausible supervision,
not equivalent to manually curated mechanism evidence.
"""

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


class ProtonTransferAdapter:
    source_id = "proton_transfer"

    def __init__(
        self,
        *,
        source_version: str = "figshare_30875087",
    ) -> None:
        self.source_version = source_version

    def normalize(
        self,
        record: Mapping[str, Any],
        *,
        split: str,
    ) -> SourceBundle:
        row = normalized_row(record)
        smirks, arrows = resolve_smirks_and_arrows(row)
        record_id = first_present(
            row,
            ("reaction_id", "id", "record_id"),
        ) or stable_hash({"smirks": smirks, "arrows": arrows}, prefix="pt")
        source = first_present(row, ("source", "original_source", "generator"))
        acid_class = first_present(row, ("acid_class", "acid_type"))
        base_class = first_present(row, ("base_class", "base_type"))

        context = Context(
            domain=Domain.SOLUTION_ORGANIC,
            metadata={
                "source": self.source_id,
                "corpus_type": "enumerated_plausible",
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
            evidence=EvidenceKind.TEMPLATE_IMPUTED,
            event_family="proton_transfer",
            radical=False,
            metadata={
                "corpus_type": "enumerated_plausible",
                "generator_source": source or None,
                "acid_class": acid_class or None,
                "base_class": base_class or None,
            },
        )

    def audit_bundle(self, bundle: SourceBundle) -> tuple[str, ...]:
        warnings = []
        if len(bundle.events) != 1:
            warnings.append("proton-transfer record should contain one event")
        return tuple(warnings)
