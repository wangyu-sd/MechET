"""Standard product-character decoder attached to the shared CRN graph encoder."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from .grounded_graph import GroundedGraph, GroundedGraphEncoder


class CharVocab:
    pad_id = 0
    bos_id = 1
    eos_id = 2

    def __init__(self, characters: str) -> None:
        if not characters or len(set(characters)) != len(characters):
            raise ValueError("forward product character vocabulary invalid")
        self.characters = characters
        self._lookup = {char: index + 3 for index, char in enumerate(characters)}
        self._reverse = {index: char for char, index in self._lookup.items()}
        self.size = len(characters) + 3

    def char_id(self, character: str) -> int:
        try:
            return self._lookup[character]
        except KeyError as exc:
            raise ValueError("product character absent from training vocabulary") from exc

    def teacher_forcing(self, target: str) -> tuple[list[int], list[int]]:
        if not target:
            raise ValueError("empty forward product target")
        characters = [self.char_id(character) for character in target]
        return [self.bos_id, *characters], [*characters, self.eos_id]

    def decode(self, tokens: list[int]) -> str:
        if any(token not in self._reverse for token in tokens):
            raise ValueError("generated output contains a non-character token")
        return "".join(self._reverse[token] for token in tokens)


class ForwardAdapter(nn.Module):
    """Trainable A3 graph encoder and causal product decoder with graph cross-attention."""

    def __init__(self, *, vocab_size: int, hidden_dim: int,
                 graph_layers: int, decoder_heads: int, decoder_layers: int,
                 decoder_ff_dim: int, decoder_dropout: float,
                 max_output_characters: int) -> None:
        super().__init__()
        if (vocab_size < 5 or hidden_dim < 8 or graph_layers < 1
                or decoder_heads < 1 or hidden_dim % decoder_heads
                or decoder_layers < 1 or max_output_characters < 1):
            raise ValueError("forward adapter capacity invalid")
        self.max_output_characters = max_output_characters
        self.encoder = GroundedGraphEncoder(
            hidden_dim=hidden_dim, num_layers=graph_layers, dropout=0.0)
        self.character_embedding = nn.Embedding(vocab_size, hidden_dim)
        self.position_embedding = nn.Embedding(max_output_characters + 2, hidden_dim)
        layer = nn.TransformerDecoderLayer(
            d_model=hidden_dim, nhead=decoder_heads,
            dim_feedforward=decoder_ff_dim, dropout=decoder_dropout,
            batch_first=True)
        self.decoder = nn.TransformerDecoder(layer, num_layers=decoder_layers)
        self.output_head = nn.Linear(hidden_dim, vocab_size)

    def _decode_logits(self, nodes: torch.Tensor, pooled: torch.Tensor,
                       input_ids: list[int]) -> torch.Tensor:
        if not input_ids or len(input_ids) > self.max_output_characters + 1:
            raise ValueError("forward decoder input length invalid")
        device = nodes.device
        ids = torch.tensor(input_ids, dtype=torch.long, device=device)
        positions = torch.arange(len(input_ids), device=device)
        query = (self.character_embedding(ids) + self.position_embedding(positions)
                 + pooled.unsqueeze(0))
        causal_mask = torch.triu(torch.ones(len(ids), len(ids), dtype=torch.bool,
                                           device=device), diagonal=1)
        hidden = self.decoder(query.unsqueeze(0), nodes.unsqueeze(0),
                              tgt_mask=causal_mask)
        return self.output_head(hidden[0])

    def logits(self, graph: GroundedGraph, input_ids: list[int]) -> torch.Tensor:
        nodes, pooled = self.encoder(graph)
        return self._decode_logits(nodes, pooled, input_ids)

    def loss(self, graph: GroundedGraph, vocab: CharVocab, target: str) -> torch.Tensor:
        inputs, labels = vocab.teacher_forcing(target)
        logits = self.logits(graph, inputs)
        target_ids = torch.tensor(labels, dtype=torch.long, device=logits.device)
        return F.cross_entropy(logits, target_ids)

    @torch.no_grad()
    def greedy(self, graph: GroundedGraph, vocab: CharVocab) -> tuple[str, bool]:
        self.eval()
        nodes, pooled = self.encoder(graph)
        tokens = [vocab.bos_id]
        generated = []
        for _ in range(self.max_output_characters + 1):
            next_id = int(self._decode_logits(nodes, pooled, tokens)[-1].argmax())
            if next_id == vocab.eos_id:
                return vocab.decode(generated), True
            if next_id in (vocab.pad_id, vocab.bos_id):
                return vocab.decode(generated), False
            if len(generated) == self.max_output_characters:
                return vocab.decode(generated), False
            generated.append(next_id)
            tokens.append(next_id)
        return vocab.decode(generated), False

    @torch.no_grad()
    def beam(self, graph: GroundedGraph, vocab: CharVocab, *,
             width: int) -> tuple[tuple[str, bool, float], ...]:
        """Return raw character beams ranked by summed log probability.

        PAD and BOS cannot be generated. An unfinished sequence at the
        character limit remains in the list but is ineligible for exact
        chemical scoring. No reference product or RDKit validity filter enters
        candidate generation.
        """
        if width < 1:
            raise ValueError("forward beam width must be positive")
        self.eval()
        nodes, pooled = self.encoder(graph)
        beams: list[tuple[tuple[int, ...], float, bool]] = [
            ((vocab.bos_id,), 0.0, False)]
        for _ in range(self.max_output_characters + 1):
            expanded: list[tuple[tuple[int, ...], float, bool]] = []
            for tokens, score, finished in beams:
                if finished:
                    expanded.append((tokens, score, True))
                    continue
                logits = self._decode_logits(nodes, pooled, list(tokens))[-1]
                valid_log_probs = F.log_softmax(logits, dim=-1)[vocab.eos_id:]
                count = min(width, valid_log_probs.numel())
                values, indices = torch.topk(valid_log_probs, count)
                for value, index in zip(values.tolist(), indices.tolist(), strict=True):
                    next_id = index + vocab.eos_id
                    next_score = score + float(value)
                    if next_id == vocab.eos_id:
                        expanded.append((tokens, next_score, True))
                    elif len(tokens) - 1 == self.max_output_characters:
                        expanded.append((tokens, next_score, False))
                    else:
                        expanded.append((tokens + (next_id,), next_score, False))
            distinct = {}
            for item in expanded:
                key = (item[0], item[2])
                if key not in distinct or item[1] > distinct[key][1]:
                    distinct[key] = item
            beams = sorted(distinct.values(),
                           key=lambda item: (-item[1], item[0], item[2]))[:width]
            if all(finished for _, _, finished in beams):
                break
        return tuple((vocab.decode(list(tokens[1:])), finished, score)
                     for tokens, score, finished in beams)
