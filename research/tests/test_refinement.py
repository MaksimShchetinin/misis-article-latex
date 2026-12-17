import unittest
import numpy as np
from refinement import assign, hierarchy, unit


class RefinementTest(unittest.TestCase):
    def test_description_chain_cannot_merge_incompatible_endpoints(self):
        x = unit(np.array([[1., 0.], [1., .01], [1., .03]]))
        d = unit(np.array([[1., 0.], [1., 1.], [0., 1.]]))
        labels = np.arange(3)
        cuts, log = hierarchy(x, labels, d, .6, .2, 1)
        self.assertEqual(set(cuts), {2, 3})
        self.assertEqual(log[0]["parents"], [[0], [1]])
        unrestricted, _ = hierarchy(x, labels, None, 0, .2, 1)
        self.assertIn(1, unrestricted)

    def test_predictions_consume_document_centers(self):
        x = np.eye(3)
        np.testing.assert_array_equal(assign(x, np.array([3, 5, 7]), x[::-1]), [7, 5, 3])

    def test_failed_description_blocks_all_its_merges(self):
        x = unit(np.array([[1., 0.], [1., .01]]))
        d = np.array([[1., 1.], [0., 0.]])
        cuts, _ = hierarchy(x, np.arange(2), d, .6, .2, 1)
        self.assertEqual(set(cuts), {2})
