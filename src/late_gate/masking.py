"""Position masks for the Backtrack Protocol (Section 3.1 and Eq. 3)."""

from dataclasses import dataclass
from typing import Optional

import torch
from torch import Tensor


@dataclass(frozen=True)
class ProtocolMasks:
    """Boolean tensors [batch, time]. Targets index labels, edit indexes queries."""

    valid: Tensor
    prefix: Tensor
    reflection: Tensor
    edit: Tensor
    targets: Tensor

    def attention_bias(self, dtype: torch.dtype, *, barrier: bool) -> Tensor:
        """Additive bias [B, 1, T, T] shared by attention heads at every depth."""
        t = self.valid.size(1)
        pos = torch.arange(t, device=self.valid.device)
        causal = pos[:, None] >= pos[None, :]
        allowed = causal & self.valid[:, None, :]
        if barrier:
            # The marker can read R. Only S and U2 lose the direct path to R.
            allowed = allowed & ~(self.edit[:, :, None] & self.reflection[:, None, :])
        # An ignored padding query attends only to itself, avoiding softmax(-inf, ...).
        allowed = torch.where(self.valid[:, :, None], allowed, pos[:, None] == pos[None, :])
        bias = torch.zeros_like(allowed, dtype=dtype)
        return bias.masked_fill(~allowed, -torch.inf).unsqueeze(1)


def protocol_masks(
    input_ids: Tensor,
    *,
    backtrack_id: int,
    valid: Tensor,
    response: Tensor,
    reflection: Optional[Tensor] = None,
) -> ProtocolMasks:
    """Build masks for one assistant response per row.

    The response mask covers U1, H, optional R, [BACKTRACK], S and U2.
    A marker inside the user prompt cannot start an edit. On an ordinary
    response with no marker, all response tokens remain language-model targets.
    """
    if input_ids.ndim != 2 or input_ids.size(1) == 0:
        raise ValueError("Expected token IDs of shape [batch, time] with time > 0.")
    if reflection is None:
        reflection = torch.zeros_like(input_ids, dtype=torch.bool)
    for mask in (valid, response, reflection):
        if mask.shape != input_ids.shape or mask.dtype != torch.bool:
            raise ValueError("Each mask must be boolean and match the token IDs.")
    response = response & valid
    hit = input_ids.eq(backtrack_id) & response
    seen = hit.cumsum(dim=1).gt(0)
    after = torch.zeros_like(seen)
    after[:, 1:] = seen[:, :-1]
    has_marker = seen[:, -1:]
    before = response & has_marker & ~seen
    if (reflection & ~before).any():
        raise ValueError("Reflection tokens must precede the first response marker.")
    return ProtocolMasks(
        valid=valid,
        prefix=before & ~reflection,
        reflection=reflection,
        edit=response & after,
        targets=response & ~before,
    )
