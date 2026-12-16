"""Run on CPU or Alliance CUDA. Explicitly skipped when PyTorch is absent."""
import unittest
import numpy as np
try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "PyTorch not installed")
class EncoderTests(unittest.TestCase):
    def test_ragged_batch_and_equivariance(self):
        from rlo2.problems import knapsack, gap, cvrp
        from rlo2.model import Model
        from rlo2.environment import Environment
        from rlo2.encoding import GraphBuilder
        from rlo2.encoder import Encoder

        models = [knapsack(9, 1).model, gap(7, 2).model, cvrp(5, 3).model]
        states = [Environment(m).reset() for m in models]
        builder = GraphBuilder()
        graph = builder.build(models, states)
        torch.manual_seed(7)
        net = Encoder.for_graph(graph, width=32, layers=2, heads=4)
        net.eval()
        with torch.no_grad():
            out = net(graph)
            for i, (m, s) in enumerate(zip(models, states)):
                single = net(builder.build([m], [s]))
                a, b = graph.offsets["var"][i:i+2]
                torch.testing.assert_close(out.variables[a:b], single.variables, atol=2e-5, rtol=2e-5)
                torch.testing.assert_close(out.global_context[i], single.global_context[0],
                                           atol=2e-5, rtol=2e-5)
            m = models[1]
            rng = np.random.default_rng(8)
            r, j = rng.permutation(m.m), rng.permutation(m.n)
            pm = Model(m.A[r][:, j], m.c[j], m.row_lower[r], m.row_upper[r],
                       m.lower[j], m.upper[j], m.kinds[j])
            enc1 = net(builder.build([m], [Environment(m).reset()]))
            enc2 = net(builder.build([pm], [Environment(pm).reset()]))
            torch.testing.assert_close(enc2.variables, enc1.variables[j], atol=2e-5, rtol=2e-5)
            torch.testing.assert_close(enc2.constraints, enc1.constraints[r], atol=2e-5, rtol=2e-5)
            torch.testing.assert_close(enc2.global_context, enc1.global_context, atol=2e-5, rtol=2e-5)
        # Learning can later attach differentiable heads to all outputs.
        net.train()
        out = net(graph)
        loss = out.variables[:, 0].sum() + out.constraints[:, 0].sum() + out.global_context[:, 0].sum()
        loss.backward()
        self.assertTrue(all(p.grad is None or torch.isfinite(p.grad).all() for p in net.parameters()))
        if torch.cuda.is_available():
            net = net.cuda()
            gpu = net(graph.to("cuda"))
            self.assertTrue(torch.isfinite(gpu.variables).all())


if __name__ == "__main__":
    unittest.main()
