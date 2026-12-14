# See but Don't Say

**Layer-Asymmetric Attention Gating for LLM Safety Editing**

Hongyu Yan and Ming Jin · Virginia Tech · AAAI 2027 Main Track

[Project page](https://01yan.github.io/Late-Gate/) · [Interactive demo](https://01yan.github.io/Late-Gate/#attention) · [Results](https://01yan.github.io/Late-Gate/#results) · [Citation](#citation)

How can a language model read an unsafe passage closely enough to rewrite it without repeating it? **Late-Gate** keeps the draft visible to early layers. Once the model emits `[BACKTRACK]`, later layers reduce attention to individual keys that the gate scores as unsafe.

![Late-Gate on Gemma-3-4B-IT. A gate MLP reads layer 23 and biases attention from edit queries at layers 24–33.](assets/late-gate.png)

## Implementation

This PyTorch reference implementation follows Section 3 of the paper. In the Gemma-3-4B-IT configuration, the gate reads the output of layer 23 and applies a log bias in layers 24–33. The same gate values are shared across heads and gated layers.

| Component | Source | Paper |
| --- | --- | --- |
| Edit positions, causal attention and reflection barrier | [masking.py](src/late_gate/masking.py) | Fig. 1, Eq. 3 |
| Gate MLP and layer-specific attention bias | [gate_controller.py](src/late_gate/gate_controller.py) | Fig. 2, Eqs. 1–2 |
| Next-token loss, distillation and gate supervision | [losses.py](src/late_gate/losses.py) | Eq. 4 |
| Teacher and student passes with a joint parameter update | [protocol_trainer.py](src/late_gate/protocol_trainer.py) | §3.4 |

### Training interface

The two views in Figure 1 share token positions. The teacher can read the reflection directly. In the student pass, the retraction marker can read the reflection, while subsequent queries cannot attend to it directly. The marker is a prediction target. Gating starts at the next query.

For an existing decoder and a tokenized batch, the following code performs one update.

```python
from late_gate import GateController, LateGate, protocol_masks, train_step
from torch.optim import AdamW

model = LateGate(embedding, blocks, readout, GateController(d_model=hidden_size))
optimizer = AdamW(model.parameters(), lr=2e-5)
masks = protocol_masks(input_ids, backtrack_id=marker_id, valid=valid,
                       response=response, reflection=reflection)
losses = train_step(model, optimizer, input_ids, masks, danger)
```

- **Decoder.** Each block accepts `block(hidden, attention_mask=bias)` and returns hidden states. The additive bias has shape `[batch, 1, time, time]`. The readout includes the final normalization and vocabulary projection.
- **Batch.** Token IDs and boolean masks share shape `[batch, time]`. The response mask covers the assistant tokens including any reflection. The danger mask marks labeled positions in the draft prefix.
- **Inference.** Omit the reflection. Use `model(input_ids, masks, gate_on=False)` for the Gate-OFF comparison with identical weights.

### Install and test

```sh
python -m pip install -e .
python -m unittest discover -s tests -v
```

The [CPU tests](tests/test_late_gate.py) check attention paths, token alignment, gradients and a parameter update.

## Citation

```bibtex
@inproceedings{yan2027lategate,
  title = {See but Don't Say: Layer-Asymmetric Attention Gating for {LLM} Safety Editing},
  author = {Yan, Hongyu and Jin, Ming},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year = {2027}
}
```
