import unittest

import torch
from six_anchor import anchored, frozen


class Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.bn = torch.nn.BatchNorm1d(2)
        self.head = torch.nn.Linear(2, 4)

    def forward(self, x, p):
        y = self.head(self.bn(x + p[:, None]))
        return y[:, 0], y[:, 1:]


class TestAnchor(unittest.TestCase):
    def test_control_and_teacher(self):
        net = Tiny()
        assert net.bn.running_mean is not None
        before = net.bn.running_mean.clone()
        ref = frozen(net)
        inputs = [
            torch.randn(12, 2),
            torch.zeros(12),
            torch.arange(12) % 3,
            torch.ones(12),
            torch.ones(12),
        ]
        v, logits = net(*inputs[:2])
        loss = anchored(ref, inputs, v, logits, 6)
        self.assertAlmostEqual(
            loss.item(),
            torch.nn.functional.cross_entropy(logits[:6], inputs[2][:6]).item(),
            places=5,
        )
        loss.backward()
        assert net.head.weight.grad is not None
        self.assertGreater(net.head.weight.grad.abs().sum().item(), 0)
        self.assertTrue(
            all(not p.requires_grad and p.grad is None for p in ref.parameters())
        )
        self.assertTrue(torch.equal(before, net.bn.running_mean))
        self.assertGreater(anchored(ref, inputs, v + 1, logits, 6).item(), loss.item())


if __name__ == "__main__":
    unittest.main()
