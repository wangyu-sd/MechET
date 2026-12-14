import math

from mechet.route_joint_cache import score_key
from scripts.pr116_jepa_teacher import geometric_score, reverse_event


def test_reverse_preserves_sampled_electron_endpoints():
    event = [
        {"source": {"kind": "LP", "atoms": [1]},
         "sink": {"kind": "BOND", "atoms": [1, 2]}, "electrons": 2},
        {"source": {"kind": "BOND", "atoms": [2, 3]},
         "sink": {"kind": "ATOM", "atoms": [3]}, "electrons": 2},
    ]
    result = reverse_event(event)
    assert [move.key() for move in result] == [
        ("LP", (3,), "BOND", (2, 3), 2),
        ("BOND", (1, 2), "ATOM", (1,), 2),
    ]


def test_score_is_length_normalized_and_unavailable_propagates():
    assert math.isclose(geometric_score([0.1, 0.3]), math.exp(-0.2))
    assert geometric_score([0.1, None]) is None
    assert geometric_score([]) is None


def test_teacher_cache_distinguishes_different_mechanisms_at_same_endpoint():
    protocol = {"kind": "crn_jepa_pr18_forward_action_v1"}
    common = dict(teacher_reactants_mapped="state")
    a = dict(common, electron_events=[{"state": "context-a"}])
    b = dict(common, electron_events=[{"state": "context-b"}])
    assert score_key(protocol, a) != score_key(protocol, b)
