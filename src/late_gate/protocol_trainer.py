"""The two training views in Figure 1 and one joint optimization step."""

from typing import Iterable, Optional, Tuple

import torch
from torch import Tensor, nn

from .gate_controller import GateController
from .losses import protocol_loss
from .masking import ProtocolMasks


class LateGate(nn.Module):
    """Compose a decoder with the gate. The readout includes any final norm."""

    def __init__(self, embedding: nn.Module, layers: Iterable[nn.Module],
                 readout: nn.Module, controller: GateController):
        super().__init__()
        self.embedding = embedding
        self.layers = nn.ModuleList(layers)
        self.readout = readout
        self.controller = controller

    def forward(
        self,
        input_ids: Tensor,
        masks: ProtocolMasks,
        *,
        gate_on: bool = True,
        barrier: bool = True,
    ) -> Tuple[Tensor, Optional[Tensor]]:
        """For Gate-OFF, switch off the gate while keeping the same decoder."""
        hidden, gate_logits = self.controller(
            self.embedding(input_ids), self.layers, masks, gate_on=gate_on, barrier=barrier
        )
        return self.readout(hidden), gate_logits


def train_step(
    model: LateGate,
    optimizer: torch.optim.Optimizer,
    input_ids: Tensor,
    masks: ProtocolMasks,
    danger: Tensor,
) -> dict[str, Tensor]:
    """Update the decoder and gate on one tokenized batch.

    Both views use the same token positions. The teacher reads the reflection
    directly. The barrier lets the marker read the reflection while blocking
    direct attention to it from subsequent queries in the student pass.
    """
    if not (masks.targets[:, 1:] & masks.valid[:, :-1]).any():
        raise ValueError("The batch has no supervised next-token targets.")

    model.train()
    optimizer.zero_grad(set_to_none=True)
    with torch.no_grad():
        teacher, _ = model(input_ids, masks, gate_on=False, barrier=False)
    student, gate_logits = model(input_ids, masks, gate_on=True, barrier=True)
    terms = protocol_loss(student, teacher, gate_logits, input_ids, masks, danger)
    loss = terms.total()
    loss.backward()
    nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0, error_if_nonfinite=True)
    optimizer.step()

    return {
        "loss": loss.detach(),
        "ce": terms.ce.detach(),
        "kl": terms.kl.detach(),
        "gate": terms.gate.detach(),
        "binary": terms.binary.detach(),
    }
