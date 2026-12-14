"""Late-Gate, a PyTorch implementation of the method in See but Don't Say."""

from .gate_controller import GateController, GateMLP, log_gate_bias
from .losses import LossTerms, protocol_loss
from .masking import ProtocolMasks, protocol_masks
from .protocol_trainer import LateGate, train_step

__all__ = [
    "GateController", "GateMLP", "LateGate", "LossTerms", "ProtocolMasks",
    "log_gate_bias", "protocol_loss", "protocol_masks", "train_step",
]
