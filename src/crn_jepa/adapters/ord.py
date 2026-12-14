"""Open Reaction Database endpoint/context adapter.

ORD supplies endpoint/context/outcome evidence only. It never emits mechanism
edges in CRN-JEPA.
"""

from __future__ import annotations

from typing import Any

from ..chemistry.rdkit_backend import mapped_state_to_records
from ..data.endpoints import EndpointRecord
from ..ids import stable_hash
from ..schema import Context, Domain, EvidenceKind


def _enum_name(message, field_name: str) -> str:
    field = message.DESCRIPTOR.fields_by_name[field_name]
    value = int(getattr(message, field_name))
    enum_value = field.enum_type.values_by_number.get(value)
    return enum_value.name if enum_value is not None else str(value)


def _identifier_smiles(identifiers) -> str | None:
    for identifier in identifiers:
        try:
            name = _enum_name(identifier, "type")
        except Exception:
            continue
        if name in {"SMILES", "CXSMILES"} or name.endswith("_SMILES"):
            value = str(getattr(identifier, "value", "") or "").strip()
            if value:
                return value
    return None


def _compound_role(compound) -> str:
    try:
        return _enum_name(compound, "reaction_role")
    except Exception:
        return "UNSPECIFIED"


def _yield_percent(product) -> list[float]:
    values = []
    for measurement in getattr(product, "measurements", ()):
        try:
            if _enum_name(measurement, "type") != "YIELD":
                continue
            if measurement.WhichOneof("value") != "percentage":
                continue
            values.append(float(measurement.percentage.value))
        except Exception:
            continue
    return values


class ORDAdapter:
    source_id = "ord"

    def normalize_reaction(
        self,
        reaction,
        *,
        split: str,
    ) -> tuple[
        tuple,
        tuple,
        EndpointRecord,
    ]:
        reactants: list[str] = []
        solvents: list[str] = []
        catalysts: list[str] = []
        additives: list[str] = []

        for reaction_input in reaction.inputs.values():
            for compound in getattr(reaction_input, "components", ()):
                smiles = _identifier_smiles(compound.identifiers)
                if not smiles:
                    continue
                role = _compound_role(compound)
                if role == "REACTANT":
                    reactants.append(smiles)
                elif role == "SOLVENT":
                    solvents.append(smiles)
                elif role == "CATALYST":
                    catalysts.append(smiles)
                elif role in {"REAGENT", "INTERNAL_STANDARD"}:
                    additives.append(smiles)

        if not reactants:
            raise ValueError("ORD reaction has no structural REACTANT inputs")
        outcomes = list(getattr(reaction, "outcomes", ()))
        if not outcomes:
            raise ValueError("ORD reaction has no outcomes")
        final = outcomes[-1]
        products = list(getattr(final, "products", ()))
        desired = [
            product
            for product in products
            if bool(getattr(product, "is_desired_product", False))
        ]
        candidates = desired or [
            product
            for product in products
            if _compound_role(product) == "PRODUCT"
        ]
        product_smiles = [
            smiles
            for product in candidates
            if (smiles := _identifier_smiles(product.identifiers))
        ]
        if not product_smiles:
            raise ValueError("ORD reaction has no structural product endpoint")

        context = Context(
            domain=Domain.SOLUTION_ORGANIC,
            solvent=tuple(sorted(set(solvents))),
            catalyst=tuple(sorted(set(catalysts))),
            additives=tuple(sorted(set(additives))),
            metadata={"source": "ord"},
        )
        start_species, start_state = mapped_state_to_records(
            ".".join(reactants),
            context=context,
        )
        end_species, end_state = mapped_state_to_records(
            ".".join(product_smiles),
            context=context,
        )
        record_id = str(getattr(reaction, "reaction_id", "") or "")
        if not record_id:
            record_id = stable_hash(
                {
                    "start": start_state.state_id,
                    "end": end_state.state_id,
                },
                prefix="ord",
            )
        yields = [
            value
            for product in candidates
            for value in _yield_percent(product)
        ]
        endpoint = EndpointRecord(
            endpoint_id=stable_hash(
                {
                    "record_id": record_id,
                    "start": start_state.state_id,
                    "end": end_state.state_id,
                },
                prefix="endpoint",
            ),
            source_dataset=self.source_id,
            source_record_id=record_id,
            split=split,
            start_state_id=start_state.state_id,
            end_state_id=end_state.state_id,
            evidence=EvidenceKind.EXPERIMENTAL_ENDPOINT,
            outcomes={
                "yield_percent": yields or None,
            },
            metadata={
                "desired_product_count": len(desired),
                "product_count": len(product_smiles),
            },
        )
        species_by_id = {
            item.species_id: item
            for item in tuple(start_species) + tuple(end_species)
        }
        return (
            tuple(species_by_id.values()),
            (start_state, end_state),
            endpoint,
        )
