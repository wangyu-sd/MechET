"""Optional trainable CRN-JEPA building blocks."""

try:
    from .event_encoder import ElectronEventEncoder, EventSequenceEncoder
    from .graph_encoder import GraphStateEncoder
    from .grounded_event_policy import GroundedElectronFlowPolicy
    from .grounded_graph import GroundedGraphEncoder
    from .jepa import EMATarget, LatentFuturePredictor, jepa_loss
    from .structured_proposer import StructuredEventProposer
    from .world_model import CRNJEPA, EventPolicyHead, ReachabilityHead
    from .world_v2 import CRNWorldV2, EMAWorldEncoder
    from .world_objective import noncollapsed_world_loss
except ImportError:
    ElectronEventEncoder = None
    EventSequenceEncoder = None
    GraphStateEncoder = None
    GroundedElectronFlowPolicy = None
    GroundedGraphEncoder = None
    EMATarget = None
    LatentFuturePredictor = None
    jepa_loss = None
    StructuredEventProposer = None
    CRNJEPA = None
    EventPolicyHead = None
    ReachabilityHead = None
    CRNWorldV2 = None
    EMAWorldEncoder = None
    noncollapsed_world_loss = None

__all__ = [
    "ElectronEventEncoder",
    "EventSequenceEncoder",
    "GraphStateEncoder",
    "GroundedElectronFlowPolicy",
    "GroundedGraphEncoder",
    "EMATarget",
    "LatentFuturePredictor",
    "jepa_loss",
    "StructuredEventProposer",
    "CRNJEPA",
    "EventPolicyHead",
    "ReachabilityHead",
    "CRNWorldV2",
    "EMAWorldEncoder",
    "noncollapsed_world_loss",
]
