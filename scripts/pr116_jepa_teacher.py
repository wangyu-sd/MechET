"""Score executor-verified local forward events with the frozen CRN-JEPA PR18 action head."""
import argparse
from collections import Counter
import json
import math
import sys
from contextlib import redirect_stdout
from pathlib import Path
from statistics import fmean

import torch

from crn_jepa.adapters.flower_forward import invert_flow_moves
from crn_jepa.grounded_actions import (
    GroundedMove,
    MechETGroundedInventory,
    canonicalize_lp_atom_move,
)
from crn_jepa.models.grounded_graph import build_grounded_graph
from crn_jepa.models.pr18_full_corpus_objectives import teacher_forced_from_tokens
from crn_jepa.models.pr18_full_corpus_world import DirectionalCRNPretrainFull
from mechet.forward_expert import verify_electron_step
from mechet.proof_program import sides_equal


def reverse_event(raw_moves):
    moves = [canonicalize_lp_atom_move(GroundedMove.from_raw(row)) for row in raw_moves]
    return tuple(GroundedMove.from_raw(row)
                 for row in invert_flow_moves([move.to_raw() for move in moves]))


def geometric_score(losses):
    if not losses or any(loss is None for loss in losses):
        return None
    return math.exp(-fmean(losses))


def prepare_event(event):
    try:
        moves = reverse_event(event["retro_moves"])
        state = event["forward_state"]
        replay = verify_electron_step(state, [move.to_raw() for move in moves])
        if not replay.get("ok") or not sides_equal(
                replay.get("state_smiles", ""), event["expected_successor"], ignore_maps=False):
            return None, "noninvertible_event"
        graph = build_grounded_graph(state, None)
        inventory = MechETGroundedInventory(state)
        for move in moves:
            if move.source not in inventory.sources or move.sink not in inventory.compatible_sinks(move.source):
                return None, "outside_grounded_inventory"
    except ValueError:
        return None, "unsupported_event"
    return (graph, inventory, moves), ""


DIRECTIONS = ("retrosynthetic_inverse", "chemical_forward")


def prepare_direction(event, direction):
    if direction == "chemical_forward":
        return prepare_event(event)
    if direction != "retrosynthetic_inverse":
        raise ValueError("unsupported direction")
    try:
        state = event["expected_successor"]
        moves = tuple(canonicalize_lp_atom_move(GroundedMove.from_raw(raw))
                      for raw in event["retro_moves"])
        replay = verify_electron_step(state, [move.to_raw() for move in moves])
        if not replay.get("ok") or not sides_equal(
                replay.get("state_smiles", ""), event["forward_state"], ignore_maps=False):
            return None, "inverse_replay_mismatch"
        graph = build_grounded_graph(state, None)
        inventory = MechETGroundedInventory(state)
        if any(move.source not in inventory.sources or move.sink not in inventory.compatible_sinks(move.source)
               for move in moves):
            return None, "outside_grounded_inventory"
    except (ValueError, KeyError, TypeError):
        return None, "unsupported_event"
    return (graph, inventory, moves), ""


def predict_directions(config, queries, policy):
    results = [{} for _ in queries]
    pending = []
    for i, row in enumerate(queries):
        (event,) = row["electron_events"]
        for direction in DIRECTIONS:
            value, reason = prepare_direction(event, direction)
            if value is None:
                results[i][direction] = dict(nll=None,status=reason,exact_replay=False,
                                             cardinality=len(event["retro_moves"]))
            else:
                pending.append((i,direction,*value))
    pending.sort(key=lambda item:len(item[2].atom_maps))
    with torch.inference_mode():
        for offset in range(0,len(pending),config["batch_size"]):
            batch = pending[offset:offset+config["batch_size"]]
            tokens, pools = policy.graph_encoder.forward_packed(tuple(item[2] for item in batch))
            losses = []
            for (_,direction,graph,inventory,moves),nodes,pooled in zip(batch,tokens,pools,strict=True):
                context = policy.direction_context(pooled,direction)
                prefix = torch.tanh(policy.prefix_init(context))
                losses.append(teacher_forced_from_tokens(policy,graph,inventory,moves,nodes,context,prefix))
            for (i,direction,_,_,moves),value in zip(batch,torch.stack(losses).tolist(),strict=True):
                if not math.isfinite(value) or value < 0:
                    raise ValueError("invalid PR18 action NLL")
                results[i][direction] = dict(nll=value,status="scored",exact_replay=True,
                                             cardinality=len(moves))
    return results


def load_teacher(config):
    checkpoint = torch.load(config["checkpoint"], map_location="cpu", weights_only=False, mmap=True)
    run = checkpoint["run_config"]
    model = DirectionalCRNPretrainFull(
        hidden_dim=run["hidden_dim"], graph_layers=run["graph_layers"], num_heads=run["heads"],
    )
    model.load_state_dict(checkpoint["model"], strict=True)
    return model.eval()


def predict(config, queries, policy=None):
    if policy is None:
        torch.set_num_threads(config["threads"])
        model = load_teacher(config)
        policy = model.policy.to(config.get("device", "cuda:0"))
    pending = {}
    reaction_keys = []
    losses = {}
    masked = Counter()
    for row in queries:
        keys = []
        for event in row["electron_events"]:
            key = json.dumps(event, sort_keys=True, separators=(",", ":"))
            keys.append(key)
            if key in pending or key in losses:
                continue
            payload, reason = prepare_event(event)
            if payload is None:
                losses[key] = None
                masked[reason] += 1
            else:
                pending[key] = payload
        reaction_keys.append(keys)

    items = sorted(pending.items(), key=lambda x: len(x[1][0].atom_maps))
    with torch.inference_mode():
        for offset in range(0, len(items), config["batch_size"]):
            batch = items[offset:offset + config["batch_size"]]
            graphs = tuple(item[1][0] for item in batch)
            tokens, pools = policy.graph_encoder.forward_packed(graphs)
            values = []
            for (_, (graph, inventory, moves)), nodes, pooled in zip(batch, tokens, pools, strict=True):
                context = policy.direction_context(pooled, "chemical_forward")
                prefix = torch.tanh(policy.prefix_init(context))
                values.append(teacher_forced_from_tokens(
                    policy, graph, inventory, moves, nodes, context, prefix,
                ))
            for (key, _), loss in zip(batch, torch.stack(values).tolist(), strict=True):
                if not math.isfinite(loss) or loss < 0:
                    raise ValueError("invalid PR18 action NLL")
                losses[key] = loss

    scores = [geometric_score([losses[key] for key in keys]) for keys in reaction_keys]
    print(json.dumps(dict(event="pr18-teacher-scoring-complete", reactions=len(scores),
                          scored_reactions=sum(x is not None for x in scores),
                          distinct_scored_events=len(pending), masked_events=dict(masked))), flush=True)
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("input", type=Path, nargs="?")
    parser.add_argument("output", type=Path, nargs="?")
    parser.add_argument("--serve", action="store_true")
    args = parser.parse_args()
    config = json.loads(args.config.read_bytes())
    if args.serve:
        torch.set_num_threads(config["threads"])
        model = load_teacher(config)
        policy = model.policy.to(config.get("device", "cuda:0"))
        print(json.dumps(dict(ready="crn_jepa_pr18")), flush=True)
        for line in sys.stdin:
            with redirect_stdout(sys.stderr):
                queries = json.loads(line)
                scores = (predict_directions(config,queries,policy) if config.get("bidirectional")
                          else predict(config,queries,policy=policy))
            print(json.dumps(scores, allow_nan=False, separators=(",", ":")), flush=True)
        return
    if args.input is None and args.output is None:
        torch.set_num_threads(config["threads"])
        model = load_teacher(config)
        print(json.dumps(dict(event="pr18-teacher-checkpoint-loaded",
                              policy_parameters=sum(p.numel() for p in model.policy.parameters()))),
              flush=True)
        return
    if args.input is None or args.output is None:
        parser.error("input and output must be supplied together")
    response = predict(config, json.loads(args.input.read_bytes()))
    args.output.write_text(json.dumps(response, allow_nan=False, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
