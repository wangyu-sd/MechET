"""Frozen Phase-3 current-only policy as a persistent-CRN event generator."""

from __future__ import annotations

from pathlib import Path

import torch

from .artifacts import sha256_file
from .grounded_actions import MechETGroundedInventory
from .models.grounded_event_policy import GroundedElectronFlowPolicy, decode_events
from .models.grounded_graph import build_grounded_graph
from .persistent_crn import ScoredProposal


class Phase3CurrentOnlyGenerator:
    """Decode complete events without reference mechanisms or endpoints."""

    def __init__(
        self,
        checkpoint: Path,
        *,
        expected_sha256: str | None = None,
        device: str | torch.device | None = None,
        beam_size: int = 16,
        source_width: int = 8,
        sink_width: int = 8,
        move_width: int = 16,
    ) -> None:
        checkpoint = Path(checkpoint)
        if expected_sha256 is not None and sha256_file(checkpoint) != expected_sha256:
            raise ValueError("Phase-3 checkpoint SHA mismatch")
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        payload = torch.load(checkpoint, map_location=self.device, weights_only=True)
        if not bool(payload.get("current_only", False)):
            raise ValueError("Phase-3 generator requires a current-only checkpoint")
        self.model = GroundedElectronFlowPolicy(
            hidden_dim=int(payload["hidden_dim"]),
            num_graph_layers=int(payload["graph_layers"]),
            max_event_moves=int(payload.get("max_event_moves", 5)),
        ).to(self.device)
        self.model.load_state_dict(payload["model"])
        self.model.eval()
        self.beam_size = beam_size
        self.source_width = source_width
        self.sink_width = sink_width
        self.move_width = move_width
        self.decoder_move_expansions = 0

    def propose(
        self,
        session,
        *,
        event_depth: int,
        remaining_budget: int,
        limit: int,
    ) -> tuple[ScoredProposal, ...]:
        if limit < 1:
            return ()
        mapped_smiles = str(
            session.occurrence.private_payload.get("mapped_smiles") or ""
        )
        if not mapped_smiles:
            raise ValueError("current occurrence lacks private mapped_smiles")
        graph = build_grounded_graph(mapped_smiles, None)
        inventory = MechETGroundedInventory(mapped_smiles)
        decoded, diagnostics = decode_events(
            self.model,
            graph,
            inventory,
            event_depth=event_depth,
            remaining_budget=remaining_budget,
            beam_size=self.beam_size,
            source_width=self.source_width,
            sink_width=self.sink_width,
            move_width=self.move_width,
            max_results=limit,
        )
        self.decoder_move_expansions += diagnostics.expanded_moves
        return tuple(
            ScoredProposal(
                event=session.grounded_flow_event(
                    tuple(move.to_raw() for move in item.moves)
                ),
                logprob=item.logprob,
            )
            for item in decoded
        )
