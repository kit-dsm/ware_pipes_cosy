import unittest

from cosy.core.tree import Tree

from ware_ops_pipes.search.kernel import OrderedRootedSubtreeKernel


def _pipeline(routing, batching):
    return Tree(routing, [Tree(batching, [Tree("GreedyItemAssignment")])])


class OrderedRootedSubtreeKernelTests(unittest.TestCase):
    def setUp(self):
        self.trees = [
            _pipeline("RatliffRosenthalRouting", "SeedBatching"),
            _pipeline("RatliffRosenthalRouting", "FifoBatching"),   # same router
            _pipeline("ReturnRouting", "RandomBatching"),           # unrelated
        ]

    def test_shared_final_stage_raises_similarity(self):
        K = OrderedRootedSubtreeKernel()(self.trees)
        self.assertGreater(K[0, 1], K[0, 2])

    def test_without_labels_the_final_stage_is_invisible(self):
        K = OrderedRootedSubtreeKernel(include_labels=False)(self.trees)
        self.assertAlmostEqual(K[0, 1], K[0, 2])

    def test_normalised_kernel_is_symmetric_with_unit_diagonal(self):
        K = OrderedRootedSubtreeKernel()(self.trees)
        self.assertTrue((abs(K - K.T) < 1e-12).all())
        self.assertTrue((abs(K.diagonal() - 1) < 1e-12).all())


if __name__ == "__main__":
    unittest.main()
