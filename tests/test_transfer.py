"""Check cross-species summary values, uncertainty and gene availability."""
import unittest

import numpy as np
from scipy import sparse

from phytopert import build_episode, summarize_counts, summarize_mapped_counts


class MappedSummaryTests(unittest.TestCase):
    def setUp(self):
        self.native = ["copy1", "copy2", "single", "silent", "background"]
        self.anchors = ["D", "B", "A", "C"]
        self.mapping = {"copy1": "A", "copy2": "A", "single": "B", "silent": "C", "absent": "D"}
        self.counts = np.array([[2, 1, 5, 0, 2], [0, 4, 2, 0, 14], [0, 0, 1, 0, 24], [1, 0, 0, 0, 3]])

    def test_family_means_detection_variance_and_mask(self):
        sizes = self.counts.sum(axis=1)
        for x in (self.counts, sparse.csc_matrix(self.counts)):
            summary = summarize_mapped_counts(x, self.native, self.anchors, self.mapping, "control")
            np.testing.assert_array_equal(summary.measured, [False, True, True, True])
            for i, raw in enumerate((np.zeros(4), self.counts[:, 2], self.counts[:, :2].sum(1), self.counts[:, 3])):
                features = np.column_stack([np.log1p(10000 * raw / sizes), raw > 0])
                np.testing.assert_allclose(summary.mean[i], features.mean(0), rtol=1e-6)
                np.testing.assert_allclose(summary.variance_of_mean[i], features.var(0, ddof=1) / 4, rtol=1e-6)
            self.assertEqual(summary.n_cells, 4)
            self.assertEqual(summary.endpoint_id, "control")

    def test_one_to_one_matches_native_summary_in_model_order(self):
        one_to_one = {"copy1": "A", "single": "B", "silent": "C", "absent": "D", "background": "outside_panel"}
        native_order = ["A", "unmapped", "B", "C", "outside_panel"]
        expected = summarize_counts(self.counts, native_order, self.anchors, "control")
        # Repeated identical mapping rows must not double-count any genes.
        pairs = [*one_to_one.items(), ("copy1", "A")]
        actual = summarize_mapped_counts(self.counts, self.native, self.anchors, pairs, "control")
        np.testing.assert_array_equal(actual.mean, expected.mean)
        np.testing.assert_array_equal(actual.variance_of_mean, expected.variance_of_mean)
        np.testing.assert_array_equal(actual.measured, expected.measured)

    def test_cross_species_episode_uses_joint_availability_mask(self):
        query = summarize_mapped_counts(self.counts, self.native, self.anchors, self.mapping, "query")
        control = summarize_mapped_counts(self.counts, self.native, self.anchors, {"copy1": "A"}, "control")
        treated = summarize_mapped_counts(self.counts, self.native, self.anchors, self.mapping, "treated")
        episode = build_episode(query, [control], [treated])
        np.testing.assert_array_equal(episode["available"][0, 0], [False, False, True, False])
        unobserved = summarize_mapped_counts(self.counts, self.native, self.anchors, {"absent": "A"}, "other")
        self.assertFalse(unobserved.measured.any())
        self.assertFalse(unobserved.mean.any())
        self.assertFalse(unobserved.variance_of_mean.any())

    def test_invalid_identifiers_or_counts(self):
        invalid = [
            (self.native, self.anchors, [("copy1", "A"), ("copy1", "B")]),
            (["copy1"] * 5, self.anchors, self.mapping),
            (self.native, ["A", "A"], self.mapping),
            (self.native, self.anchors, [("copy1", "")]),
            (self.native, self.anchors, ["ab"]),
            (self.native, self.anchors, [(1, "A")]),
        ]
        for names, anchors, mapping in invalid:
            with self.subTest(mapping=mapping, names=names, anchors=anchors), self.assertRaises(ValueError):
                summarize_mapped_counts(self.counts, names, anchors, mapping, "control")
        corrupted = self.counts.astype(float)
        corrupted[0, -1] = .25
        with self.assertRaisesRegex(ValueError, "raw integer counts"):
            summarize_mapped_counts(corrupted, self.native, self.anchors, self.mapping, "control")


if __name__ == "__main__":
    unittest.main()
