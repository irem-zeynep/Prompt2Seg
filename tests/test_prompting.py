import unittest
import numpy as np
from conditioning import build_positive_condition


class PromptConditionTests(unittest.TestCase):
    def test_gaussian_channels_and_multiple_points(self):
        first = build_positive_condition([(2, 3)], 8, 9, 1, 2)
        second = build_positive_condition([(6, 5)], 8, 9, 1, 2)
        combined = build_positive_condition([(2, 3), (6, 5)], 8, 9, 1, 2)
        self.assertEqual(combined.shape, (1, 3, 8, 9))
        self.assertEqual(combined.dtype, np.float32)
        np.testing.assert_array_equal(combined, np.maximum(first, second))
        np.testing.assert_array_equal(combined[:, 0], combined[:, 2])
        self.assertAlmostEqual(float(first[0, 0, 3, 3]), 2 * np.exp(-0.5) - 1, places=6)
        self.assertGreater(float(first[0, 1, 3, 3]), float(first[0, 0, 3, 3]))
        self.assertEqual(float(combined[0, 0, 5, 6]), 1)

    def test_invalid_points_and_sigmas(self):
        for points in ([], [(-1, 0)], [(9, 0)], [(0, 8)], [(0.5, 0)]):
            with self.subTest(points=points), self.assertRaises(ValueError):
                build_positive_condition(points, 8, 9)
        for sigma in (0, -1, float('nan'), float('inf')):
            with self.subTest(sigma=sigma), self.assertRaises(ValueError):
                build_positive_condition([(1, 1)], 8, 9, sigma_small=sigma)


if __name__ == '__main__':
    unittest.main()
