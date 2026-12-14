"""The key gate and its depth-dependent attention bias (Eqs. 1–2)."""

from typing import Optional, Sequence, Tuple

import torch
from torch import Tensor, nn

from .masking import ProtocolMasks


class GateMLP(nn.Module):
    """Map each contextual key representation to a scalar logit."""

    def __init__(self, d_model: int, d_gate: int = 256, init_bias: float = 0.0):
        super().__init__()
        self.fc1 = nn.Linear(d_model, d_gate)
        self.act = nn.SiLU()
        self.fc2 = nn.Linear(d_gate, 1)
        nn.init.constant_(self.fc2.bias, init_bias)
        nn.init.normal_(self.fc2.weight, mean=0.0, std=0.01)

    def forward(self, x: Tensor) -> Tensor:
        return self.fc2(self.act(self.fc1(x)))


def log_gate_bias(gates: Tensor, edit: Tensor) -> Tensor:
    """Broadcast key gates across edit queries, yielding a [B, 1, T, T] bias."""
    if gates.ndim != 2 or gates.shape != edit.shape or edit.dtype != torch.bool:
        raise ValueError("Expected matching [batch, time] gates and boolean edit mask.")
    key_bias = gates.float().clamp_min(1e-6).log()
    return edit[:, None, :, None] * key_bias[:, None, None, :]


class GateController(nn.Module):
    """Read the output of one block and bias the inputs to later blocks.

    Blocks accept (hidden, attention_mask=additive_bias) and return hidden
    states. A block with local attention must also enforce its own window.
    """

    def __init__(self, d_model: int, *, d_gate: int = 256,
                 source_layer: int = 23, start_layer: int = 24):
        super().__init__()
        if not 0 <= source_layer < start_layer:
            raise ValueError("The gate must read an earlier layer than it modifies.")
        self.source_layer = source_layer
        self.start_layer = start_layer
        self.gate_mlp = GateMLP(d_model, d_gate)

    def forward(
        self,
        hidden: Tensor,
        layers: Sequence[nn.Module],
        masks: ProtocolMasks,
        *,
        gate_on: bool = True,
        barrier: bool = True,
    ) -> Tuple[Tensor, Optional[Tensor]]:
        """Run a full sequence, returning final states and optional gate logits."""
        if self.start_layer >= len(layers):
            raise ValueError("The requested start layer is outside the decoder.")
        if hidden.ndim != 3 or hidden.shape[:2] != masks.valid.shape:
            raise ValueError("Hidden states must have shape [batch, time, hidden_size].")

        bias = masks.attention_bias(hidden.dtype, barrier=barrier)
        logits = None
        for index, layer in enumerate(layers):
            if gate_on and index == self.start_layer:
                # Compute once, then reuse the combined bias in all remaining blocks.
                delta = log_gate_bias(torch.sigmoid(logits), masks.edit)
                bias = bias + delta.to(bias.dtype)
            hidden = layer(hidden, attention_mask=bias)
            if gate_on and index == self.source_layer:
                features = hidden.to(self.gate_mlp.fc1.weight.dtype)
                logits = self.gate_mlp(features).squeeze(-1).float()
        return hidden, logits
