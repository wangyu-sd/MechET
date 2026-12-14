"""Bind PR18 teacher queries to committed and receipt-verified electron events."""
from .natural_language_electron_flow import compile_event_arguments
from .route_joint_inventory import _accepted_chain


TEACHER_KIND = "crn_jepa_pr18_forward_action_v1"


def extract_crn_input(report, index):
    reaction = report["reactions"][index]
    try:
        records, _ = _accepted_chain(report, reaction)
        events = []
        for (_, record), action in reversed(list(zip(records, reaction["actions"], strict=True))):
            if action["name"] != "apply_electron_flow":
                continue
            moves = compile_event_arguments(record["state_before"], action["arguments"])
            if not 1 <= len(moves) <= 6 or any(move.get("mode") == "BE_DELTA" for move in moves):
                return dict(status="unavailable", reason="crn_unsupported_event_form")
            events.append(dict(forward_state=record["state_after"],
                               expected_successor=record["state_before"], retro_moves=moves))
        if not events:
            return dict(status="unavailable", reason="crn_no_electron_flow")
    except (ValueError, TypeError, KeyError, AttributeError, IndexError, RuntimeError):
        return dict(status="unavailable", reason="crn_untrusted_executor_receipt")
    finish_index, finish = records[-1]
    return dict(status="eligible", finish_index=finish_index, finish_request_id=finish["request_id"],
                target_product=reaction["product"], electron_events=events)
