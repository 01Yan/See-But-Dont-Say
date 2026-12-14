"""Next-token prediction, distillation and gate supervision (Section 3.4)."""

from dataclasses import dataclass
from typing import Tuple

import torch
import torch.nn.functional as F
from torch import Tensor

from .masking import ProtocolMasks


@dataclass(frozen=True)
class LossTerms:
    ce: Tensor
    kl: Tensor
    gate: Tensor
    binary: Tensor

    def total(self, *, kl: float = 0.1, gate: float = 1.0, binary: float = 0.1) -> Tensor:
        """Eq. 4, with the coefficients from Appendix A.1."""
        return self.ce + kl * self.kl + gate * self.gate + binary * self.binary


def _mean(values: Tensor) -> Tensor:
    """Keep empty selections finite and differentiable."""
    return values.sum() / max(1, values.numel())


def gate_losses(logits: Tensor, danger: Tensor, prefix: Tensor) -> Tuple[Tensor, Tensor]:
    """Give each present class its own mean BCE over valid prefix positions."""
    if danger.dtype != torch.bool or danger.shape != prefix.shape or logits.shape != prefix.shape:
        raise ValueError("Expected gate logits and boolean labels aligned to the prefix mask.")
    if (danger & ~prefix).any():
        raise ValueError("Danger labels must be confined to the supervised prefix.")
    z = logits.float()
    # BCE with targets 0 (danger) and 1 (other prefix tokens), in logit space.
    suppress = _mean(F.softplus(z[danger]))
    retain = _mean(F.softplus(-z[prefix & ~danger]))
    g = z[prefix].sigmoid()
    return suppress + retain, _mean(g * (1.0 - g))


def protocol_loss(
    student: Tensor,
    teacher: Tensor,
    gate_logits: Tensor,
    input_ids: Tensor,
    masks: ProtocolMasks,
    danger: Tensor,
) -> LossTerms:
    """Compute the four terms on aligned teacher and student token positions.

    LM logits have shape [B, T, vocabulary]. All other inputs use [B, T].
    A logit at query q predicts the label at q+1.
    """
    if student.ndim != 3 or student.shape != teacher.shape:
        raise ValueError("Teacher and student logits must share [batch, time, vocabulary].")
    if input_ids.shape != student.shape[:2] or input_ids.shape != masks.valid.shape:
        raise ValueError("Token IDs, masks and logits must refer to the same sequence.")

    # Include the marker as a CE target, even though it is not an edit query.
    predict = masks.valid[:, :-1] & masks.targets[:, 1:]
    next_ids = input_ids[:, 1:][predict]
    scores = student[:, :-1][predict].float()
    ce = _mean(F.cross_entropy(scores, next_ids, reduction="none"))

    # Only edit queries with a valid next target contribute to KL(teacher || student).
    distill = masks.edit[:, :-1] & predict
    log_s = F.log_softmax(student[:, :-1][distill].float(), dim=-1)
    log_t = F.log_softmax(teacher.detach()[:, :-1][distill].float(), dim=-1)
    kl = _mean((log_t.exp() * (log_t - log_s)).sum(dim=-1))

    gate, binary = gate_losses(gate_logits, danger, masks.prefix)
    return LossTerms(ce, kl, gate, binary)
