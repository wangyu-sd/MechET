"""PMechDB elementary polar-step adapter."""

from __future__ import annotations

from typing import Any, Mapping

from .mechanism_common import (
    build_elementary_bundle,
    first_present,
    normalize_header,
    normalized_row,
    resolve_smirks_and_arrows,
)
from ..data.base import SourceBundle
from ..ids import stable_hash
from ..schema import Context, Domain, EvidenceKind


class PMechDBAdapter:
    source_id = "pmechdb"

    def __init__(
        self,
        *,
        source_version: str = "local_download",
        dataset_kind: str = "manual",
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
        smirks, arrows = resolve_smirks_and_arrows(row)
        record_id = first_present(
            row,
            ("reaction_id", "id", "record_id"),
        ) or stable_hash({"smirks": smirks, "arrows": arrows, "kind": self.dataset_kind}, prefix="pmech")

        solvent = first_present(row, ("solvent", "reaction_solvent", "nu_solvent"))
        temperature_text = first_present(
            row,
            ("temperature_k", "temperature", "temp_k", "temp"),
        )
        try:
            temperature_k = float(temperature_text) if temperature_text else None
        except ValueError:
            temperature_k = None

        orbital_class = first_present(
            row,
            (
                "orbital_pair_classification",
                "orbital_pair",
                "class",
                "classification",
            ),
        )
        snne = first_present(row, ("sn_n_e", "snne", "s_n_n_e"))

        context = Context(
            domain=Domain.SOLUTION_ORGANIC,
            solvent=(solvent,) if solvent else (),
            temperature_k=temperature_k,
            metadata={
                "source": self.source_id,
                "dataset_kind": self.dataset_kind,
            },
        )
        evidence = (
            EvidenceKind.EXPERT_CURATED
            if "manual" in self.dataset_kind.lower()
            else EvidenceKind.TEMPLATE_IMPUTED
        )
        return build_elementary_bundle(
            source_id=self.source_id,
            source_version=self.source_version,
            record_id=record_id,
            smirks=smirks,
            arrow_codes=arrows,
            split=split,
            context=context,
            evidence=evidence,
            event_family=orbital_class or "polar_arrow_push",
            radical=False,
            metadata={
                "dataset_kind": self.dataset_kind,
                "orbital_pair_classification": orbital_class or None,
                "sn_n_e": snne or None,
            },
        )

    def audit_bundle(self, bundle: SourceBundle) -> tuple[str, ...]:
        warnings = []
        if len(bundle.events) != 1:
            warnings.append("PMechDB record should contain exactly one event")
        if bundle.events and not bundle.events[0].moves:
            warnings.append("PMechDB event lacks parsed arrow moves")
        return tuple(warnings)
