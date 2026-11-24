import unittest
import torch
from alpha_gfn import config
from alpha_gfn.modules import _build_graph_from_rpn, SequenceEncoder
from alphagen.data.expression import UnaryOperator, BinaryOperator, RollingOperator, PairRollingOperator

class GraphTest(unittest.TestCase):
    def test_every_operator_decodes_state_ids_and_operand_roles(self):
        embedding = torch.nn.Embedding(100, 8)
        feature = 1 + len(config.OPERATORS)
        delta = feature + len(config.FEATURES)
        for index, op in enumerate(config.OPERATORS):
            with self.subTest(op=op.__name__):
                if issubclass(op, UnaryOperator):
                    args, roles = [feature], [0]
                elif issubclass(op, BinaryOperator):
                    args = [feature, feature + 1]
                    roles = [1, 1] if op.__name__ in ("Add", "Mul") else [3, 2]
                elif issubclass(op, PairRollingOperator):
                    args, roles = [feature, feature + 1, delta], [5, 4, 4]
                else:
                    self.assertTrue(issubclass(op, RollingOperator))
                    args, roles = [feature, delta], [5, 4]
                ids = [0] + args + [index + 1]
                graph = _build_graph_from_rpn(ids, embedding, 0)
                self.assertEqual(graph.edge_type.tolist(), roles)
                self.assertEqual(graph.edge_index[0].tolist(), list(range(len(args), 0, -1)))
                self.assertEqual(graph.edge_index[1].tolist(), [len(ids)-1] * len(args))
                self.assertTrue(torch.equal(graph.x, embedding(torch.tensor(ids))))

    def test_beg_and_padding_do_not_become_operands(self):
        model = SequenceEncoder(58, "gnn")
        model.eval()
        with torch.no_grad():
            a = model(torch.tensor([[0, -1, -1]]))
            b = model(torch.tensor([[0]]))
        self.assertTrue(torch.isfinite(a).all())
        torch.testing.assert_close(a, b)

if __name__ == "__main__":
    unittest.main()

