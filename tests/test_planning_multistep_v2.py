"""Unit tests for PR116 long-horizon multistep planning reward gating and schedule v2."""
import pytest

from mechet.route_adaptive import escalation
from mechet.route_adaptive_credit import (
    adaptive_slates,
    conflict_multiplier,
    lls_efficiency_factor,
    mechanism_gate,
    stereo_gate,
)


def _sample_report(min_score=0.2, fwd_score=0.15, stereo_lost=False, convergent=False,
                   cycle_fail=False, verified=False):
    c1 = dict(
        request_id="r1",
        action_key="flow1",
        censored=False,
        generated_token_ids=[1, 2],
        prompt_token_ids=[10],
        local_score=1.1,
        teacher_score=min_score,
        teacher_z={"retrosynthetic_inverse": 0.2, "chemical_forward": fwd_score},
        accepted=not cycle_fail,
        error="ROUTE_CYCLE:ancestor" if cycle_fail else "",
        duplicate_of=None,
    )
    slates = [
        dict(
            candidates=[c1],
            selections=[dict(index=0, request_id="r1", previous_in_reaction=None)],
            outcomes={0: "failed" if cycle_fail else "closed"},
            failure_leaf=cycle_fail,
        )
    ]
    reactions = [
        dict(occurrence="0", product="C[C@H](O)Br", precursors=["CC(O)Cl"] if stereo_lost else ["C[C@H](O)Cl", "Br"]),
        dict(occurrence="0.0", product="C[C@H](O)Cl", precursors=["C[C@H](O)H"]),
    ]
    if convergent:
        reactions.append(dict(occurrence="0.1", product="Br", precursors=["HBr"]))
    return dict(
        status="rejected_action" if cycle_fail else "stock_solved",
        reactions=reactions,
        reward_evidence=dict(
            structural_stock_closed=not cycle_fail,
            verified_stock_closed=verified and not cycle_fail,
        ),
        stepwise=dict(
            lane="full",
            selected_path=["r1"],
            slates=slates,
            finish_events=[],
        ),
    )


def test_mechanism_gate_penalizes_low_quality_shortcut():
    spec = dict(mech_gate_low=-0.5, mech_gate_high=0.1, mech_gate_floor=0.2)
    good = _sample_report(min_score=0.2, fwd_score=0.15)
    mid = _sample_report(min_score=-0.2, fwd_score=-0.2)
    bad = _sample_report(min_score=-0.9, fwd_score=-0.8)
    assert mechanism_gate(good["stepwise"], spec) == pytest.approx(1.0)
    assert 0.2 < mechanism_gate(mid["stepwise"], spec) < 1.0
    assert mechanism_gate(bad["stepwise"], spec) == pytest.approx(0.2)


def test_stereo_and_lls_and_conflict_gates():
    spec = dict(stereo_loss_floor=0.7, convergent_bonus=0.05, lls_decay=0.08, lls_ref=4,
                cycle_penalty_multiplier=2.5)
    assert stereo_gate(_sample_report(stereo_lost=False), spec) == 1.0
    assert stereo_gate(_sample_report(stereo_lost=True), spec) == pytest.approx(0.7)
    lin = lls_efficiency_factor(_sample_report(convergent=False), spec)
    conv = lls_efficiency_factor(_sample_report(convergent=True), spec)
    assert conv > lin
    cyc = _sample_report(cycle_fail=True)
    assert conflict_multiplier(cyc["stepwise"]["slates"][0], spec) == pytest.approx(2.5)


def test_adaptive_slates_v2_vs_legacy_backward_compat():
    base_spec = dict(
        neural_reward=0.0,
        max_neural_reward=0.12,
        rejection_penalty=0.05,
        route_baseline=0.15,
    )
    bad_closed = _sample_report(min_score=-0.9, fwd_score=-0.9)
    # Legacy (planning_reward_v2 absent) gives full 1 - 0.15 = 0.85
    _, legacy_total = next(adaptive_slates([(bad_closed,)], base_spec))
    assert legacy_total == pytest.approx(0.85)

    # V2 gates down the bad shortcut to 0.2 - 0.15 = 0.05
    v2_spec = dict(base_spec, planning_reward_v2=True)
    _, v2_total = next(adaptive_slates([(bad_closed,)], v2_spec))
    assert v2_total == pytest.approx(0.05)


def test_proactive_k2_escalation():
    spec = dict(low_score_threshold=0.05, max_extra_requests=10)
    cand = [dict(accepted=True, censored=False, teacher_score=0.2)]
    assert escalation(cand, spec, spent=0, proactive_fork=False) == 1
    assert escalation(cand, spec, spent=0, proactive_fork=True) == 2
