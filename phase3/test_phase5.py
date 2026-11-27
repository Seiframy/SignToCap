import unittest

import numpy as np

from phase5_compare import frame_grid, hand_oracle
from phase5_metrics import score


class Phase5Tests(unittest.TestCase):
    def test_grid_preserves_cadence_and_cap(self):
        indices, scheduled = frame_grid(81, 24, 6)
        np.testing.assert_array_equal(indices, np.arange(0, 81, 4))
        self.assertEqual(scheduled, 21)
        indices, scheduled = frame_grid(279, 24, 24)
        self.assertEqual((indices[0], indices[-1], len(indices), scheduled), (0, 278, 256, 279))
        self.assertTrue((np.diff(indices) > 0).all())

    def test_hand_oracle_only_replaces_hand_observations(self):
        fresh = (np.zeros((1, 1, 133, 2)), np.zeros((1, 1, 133)))
        publisher = (np.ones_like(fresh[0]), np.ones_like(fresh[1]))
        for original, result in zip(fresh, hand_oracle(dict(fresh=fresh, publisher=publisher))):
            self.assertFalse(original.any())
            self.assertFalse(result[:, :, :91].any())
            self.assertTrue(result[:, :, 91:].all())

    def test_metrics_require_paired_references(self):
        clip = dict(id="a", reference="There are 270 leagues.", caption="There are 280 leagues.",
                    model_ms=10, hit_token_limit=False)
        report = dict(split="diagnostic", conditions={"base": {"clips": [clip]}})
        pair = score(report)["conditions"]["base"]["review"][0]
        self.assertEqual((pair["missing_numerals"], pair["extra_numerals"]), (["270"], ["280"]))
        self.assertIsNone(pair["review"]["meaning"])
        report["conditions"]["other"] = {"clips": [dict(clip, reference="A different sentence.")]}
        with self.assertRaises(ValueError):
            score(report)
