"""Private TRAIN precedent and immediate, conserved FINISH credit."""
import json
from pathlib import Path
import sqlite3

from .external_route_data import edge_signature
from .route_flow_credit import contributors


def trusted_support(observed, occurrence, reference_trees):
    components = occurrence.split(".")
    if not components or components[0] != "0":
        return False
    for reference in reference_trees:
        own_key = ref_key = "0"
        for child in components[1:] + [None]:
            own = observed.get(own_key)
            ref = reference.get(ref_key)
            if own is None or ref is None or own[0] != ref[0]:
                break
            if child is None:
                return True
            own_children, ref_children = own[1], ref[1]
            index = int(child)
            structure = own_children[index]
            same_rank = own_children[:index].count(structure)
            matches = [i for i, value in enumerate(ref_children) if value == structure]
            if same_rank >= len(matches):
                break
            own_key += "." + child
            ref_key += "." + str(matches[same_rank])
    return False


class TrainIndex:
    def __init__(self, path, target, shared_db=None):
        self.owns_db = shared_db is None
        self.db = (sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro&immutable=1", uri=True)
                   if self.owns_db else shared_db)
        trees = {}
        for task_id, occurrence, signature, children in self.db.execute(
                "SELECT task_id, occurrence, signature, precursors FROM reference_edges WHERE root=?",
                (target,)):
            trees.setdefault(task_id, {})[occurrence] = signature, tuple(json.loads(children))
        self.trees = list(trees.values())
        if not self.trees:
            self.close()
            raise ValueError("target has no authenticated TRAIN reference tree")

    def classify(self, reactions):
        observed = {edge["occurrence"]: (edge_signature(edge["product"], edge["precursors"]),
                                         tuple(edge["precursors"])) for edge in reactions}
        occurrence = reactions[-1]["occurrence"]
        if trusted_support(observed, occurrence, self.trees):
            return "path_supported"
        if self.db.execute("SELECT 1 FROM precedent WHERE signature=?",
                           (observed[occurrence][0],)).fetchone():
            return "global_precedent"
        return "novel_unknown"

    def close(self):
        if self.owns_db:
            self.db.close()


class FinishLedger:
    def __init__(self, index, spec):
        self.index, self.spec = index, spec
        self.events = []
        self.paid = set()
        self.total = 0.

    def commit(self, reactions, records):
        edge = reactions[-1]
        key = edge_signature(edge["product"], edge["precursors"])
        category = self.index.classify(reactions) if self.index is not None else "not_scored_valid"
        amount = {"path_supported": self.spec["path_reward"],
                  "global_precedent": self.spec["precedent_reward"]}.get(category, 0.)
        duplicate = key in self.paid
        amount = 0. if duplicate else min(amount, max(0., self.spec["max_finish_reward"] - self.total))
        self.paid.add(key)
        self.total += amount
        finish = len(records) - 1
        flows = contributors(records, finish) if amount else []
        shifted = self.spec["finish_alpha"] * amount if flows else 0.
        parts = [(records[i]["request_id"], shifted / len(flows)) for i in flows]
        parts.append((records[finish]["request_id"], amount - shifted))
        event = dict(category=category, duplicate=duplicate, amount=amount, signature=key,
                     occurrence=edge["occurrence"], finish_request_id=records[finish]["request_id"],
                     receipt_rewards=parts)
        self.events.append(event)
        return event
