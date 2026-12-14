"""Native FlowER/ChRIMP MechSMILES arrow parsing for PR15 A0.

This adapter implements the pinned ChRIMP arrow semantics without inferring a
reaction direction from source identity. It only converts native two-electron
MechSMILES arrows into CRN grounded moves. Dataset split authentication and
executor verification remain separate gates.
"""

from __future__ import annotations

import ast

from ..grounded_actions import GroundedContainer, GroundedMove


def _atom_map(value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"invalid native FlowER atom map: {value!r}")
    return int(value)


def parse_native_arrow(arrow: str) -> GroundedMove:
    """Parse one ChRIMP MechSMILES arrow into a two-electron grounded move.

    Pinned ChRIMP semantics:
    - (a,b): atom/lone-pair attack, LP(a) -> BOND(a,b)
    - ((a,b),b): bond ionization, BOND(a,b) -> ATOM(b)
    - ((a,b),c) with c != b: bond attack, BOND(a,b) -> BOND(b,c)

    The ordered source pair is kept until the destination bond is constructed.
    This is essential for bond attacks because the second source atom is the
    propagation centre. GroundedContainer may canonicalize bond atom order only
    after that conversion.
    """
    text = str(arrow).strip()
    if not text:
        raise ValueError("empty native FlowER arrow")
    if "hv" in text.lower():
        raise ValueError(
            "photochemical MechSMILES arrows are outside exact two-electron FLOW v1"
        )
    try:
        value = ast.literal_eval(text)
    except (SyntaxError, ValueError) as exc:
        raise ValueError(f"invalid native FlowER arrow syntax: {text}") from exc

    if not isinstance(value, tuple) or len(value) != 2:
        raise ValueError(f"unsupported native FlowER arrow shape: {text}")

    source, sink = value
    if isinstance(source, int) and isinstance(sink, int):
        donor = _atom_map(source)
        acceptor = _atom_map(sink)
        if donor == acceptor:
            raise ValueError("native FlowER attack requires distinct atom maps")
        return GroundedMove(
            source=GroundedContainer("LP", (donor,)),
            sink=GroundedContainer("BOND", (donor, acceptor)),
            electrons=2,
        )

    if (
        isinstance(source, tuple)
        and len(source) == 2
        and isinstance(sink, int)
    ):
        first = _atom_map(source[0])
        centre = _atom_map(source[1])
        destination = _atom_map(sink)
        if first == centre:
            raise ValueError("native FlowER bond source requires distinct atom maps")

        source_bond = GroundedContainer("BOND", (first, centre))
        if destination == centre:
            return GroundedMove(
                source=source_bond,
                sink=GroundedContainer("ATOM", (centre,)),
                electrons=2,
            )

        # ChRIMP bond attack: ((a,b),c) moves the electron pair from a-b
        # into b-c. Construct the sink before any bond-order canonicalization.
        return GroundedMove(
            source=source_bond,
            sink=GroundedContainer("BOND", (centre, destination)),
            electrons=2,
        )

    raise ValueError(f"unsupported native FlowER arrow shape: {text}")


def parse_native_mechsmiles_moves(value: str) -> tuple[GroundedMove, ...]:
    """Parse the arrow portion of one native ChRIMP MechSMILES string."""
    text = str(value)
    smiles, separator, arrows = text.partition("|")
    if not separator:
        raise ValueError("native FlowER MechSMILES must contain '|' separator")
    if not smiles.strip():
        raise ValueError("native FlowER MechSMILES is missing the state SMILES")
    tokens = tuple(token.strip() for token in arrows.split(";") if token.strip())
    if not tokens:
        raise ValueError("native FlowER MechSMILES contains no electron arrows")
    return tuple(parse_native_arrow(token) for token in tokens)
