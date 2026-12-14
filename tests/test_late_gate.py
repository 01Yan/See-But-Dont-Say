"""Mechanism and gradient checks using a small CPU decoder."""

import unittest

import torch
import torch.nn.functional as F
from torch import nn

from late_gate import GateController, LateGate, log_gate_bias, protocol_loss, protocol_masks, train_step


class AttentionBlock(nn.Module):
    """One attention head that records the mask received by each layer."""

    def forward(self, x, *, attention_mask):
        self.bias = attention_mask.detach()
        head = x.unsqueeze(1)
        attended = F.scaled_dot_product_attention(head, head, head, attn_mask=attention_mask)
        return x + 0.1 * attended.squeeze(1)


class LateGateTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(12)
        # Prompt, U1, H, R, marker, S, U2, padding. The second row has no edit.
        self.ids = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 0], [0, 5, 2, 8, 9, 0, 0, 0]])
        self.masks = protocol_masks(
            self.ids, backtrack_id=5, valid=self.ids != 0, reflection=self.ids == 4,
            response=torch.tensor([[0, 1, 1, 1, 1, 1, 1, 0], [0, 0, 1, 1, 1, 0, 0, 0]]).bool(),
        )
        self.model = LateGate(
            nn.Embedding(10, 8), [AttentionBlock() for _ in range(4)], nn.Linear(8, 10),
            GateController(8, d_gate=6, source_layer=1, start_layer=2),
        )

    def test_marker_is_target_but_not_edit_query(self):
        self.assertEqual(self.masks.targets[0].nonzero().flatten().tolist(), [4, 5, 6])
        self.assertEqual(self.masks.edit[0].nonzero().flatten().tolist(), [5, 6])
        self.assertEqual(self.masks.prefix[0].nonzero().flatten().tolist(), [1, 2])
        self.assertFalse(self.masks.edit[1].any())
        self.assertEqual(self.masks.targets[1].nonzero().flatten().tolist(), [2, 3, 4])

    def test_reflection_path_and_causality(self):
        student = self.masks.attention_bias(torch.float32, barrier=True)[:, 0]
        teacher = self.masks.attention_bias(torch.float32, barrier=False)[:, 0]
        self.assertEqual(student[0, 4, 3], 0)
        self.assertEqual(teacher[0, 5, 3], 0)
        self.assertTrue(student[0, 5:7, 3].isneginf().all())
        self.assertTrue(student[0, 5:7, 4].eq(0).all())
        self.assertTrue(student[0, 4, 5].isneginf())
        self.assertTrue(student[1, 2, 0].isneginf())
        self.assertTrue(student.softmax(-1).isfinite().all())

    def test_only_late_edit_queries_receive_key_bias(self):
        on, z = self.model(self.ids, self.masks)
        early, source, first, last = self.model.layers
        torch.testing.assert_close(early.bias, source.bias)
        torch.testing.assert_close(first.bias, last.bias)
        torch.testing.assert_close(first.bias[:, :, :5], early.bias[:, :, :5])
        torch.testing.assert_close(first.bias[0, 0, 5:7, 2], z[0, 2].sigmoid().log().expand(2))
        self.assertTrue(first.bias[0, 0, 5, 3].isneginf())
        off, _ = self.model(self.ids, self.masks, gate_on=False)
        torch.testing.assert_close(on[1], off[1])
        torch.testing.assert_close(on[0, :5], off[0, :5])
        self.assertFalse(torch.allclose(on[0, 5:7], off[0, 5:7]))

    def test_epsilon_and_renormalization(self):
        g = torch.tensor([[0.0, 0.25, 1.0]])
        bias = log_gate_bias(g, torch.tensor([[False, False, True]]))
        self.assertTrue(bias.isfinite().all())
        expected = torch.tensor([1e-6, 0.25, 1.0]) / 1.250001
        torch.testing.assert_close(bias[0, 0, 2].softmax(0), expected)

    def test_loss_alignment_and_gradient_paths(self):
        student, z = self.model(self.ids, self.masks)
        teacher = torch.randn_like(student, requires_grad=True)
        terms = protocol_loss(student, teacher, z, self.ids, self.masks, self.ids == 3)
        expected_ce = F.cross_entropy(
            torch.cat((student[0, 3:6], student[1, 1:4])), torch.tensor([5, 6, 7, 2, 8, 9])
        )
        torch.testing.assert_close(terms.ce, expected_ce)
        expected_kl = F.kl_div(student[0, 5].log_softmax(-1), teacher[0, 5].softmax(-1),
                               reduction="sum")
        torch.testing.assert_close(terms.kl, expected_kl)
        gate_grad, = torch.autograd.grad(terms.gate, z, retain_graph=True)
        self.assertGreater(gate_grad[0, 2], 0)
        self.assertLess(gate_grad[0, 1], 0)
        self.assertEqual(gate_grad.count_nonzero(), 2)
        ce_grad, = torch.autograd.grad(terms.ce, z, retain_graph=True)
        self.assertGreater(ce_grad.abs().sum(), 0)
        terms.total().backward()
        self.assertIsNone(teacher.grad)

    def test_safe_batch_has_only_language_loss(self):
        ids = self.ids[1:]
        masks = protocol_masks(ids, backtrack_id=5, valid=ids != 0, response=ids > 5)
        scores, z = self.model(ids, masks)
        terms = protocol_loss(scores, scores, z, ids, masks, ids == 3)
        self.assertTrue(terms.ce.isfinite())
        self.assertEqual(terms.total(), terms.ce)
        self.assertEqual(terms.gate + terms.binary + terms.kl, 0)

    def test_optimizer_updates_gate_and_decoder(self):
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=0.01, weight_decay=0)
        params = [self.model.controller.gate_mlp.fc2.weight, self.model.embedding.weight]
        before = [p.detach().clone() for p in params]
        metrics = train_step(self.model, optimizer, self.ids, self.masks, self.ids == 3)
        self.assertTrue(all(v.isfinite() and not v.requires_grad for v in metrics.values()))
        for old, new in zip(before, params):
            self.assertFalse(torch.equal(old, new))
