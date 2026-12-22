import unittest

import numpy as np

from output_metrics import output_metrics


class OutputMetrics(unittest.TestCase):
  def test_signed_zero_and_nan(self):
    a = np.array([0, 0x7fc00001], np.uint32).view(np.float32)
    b = np.array([0x80000000, 0x7fc00002], np.uint32).view(np.float32)
    for x, y in zip(a, b):
      m = output_metrics([x], [y])
      self.assertTrue(m["numerically_equal"])
      self.assertFalse(m["bitwise_equal"])
      self.assertEqual(m["max_abs_err"], 0)
    self.assertTrue(output_metrics([a], [a.copy()])["bitwise_equal"])

  def test_structure_and_nonfinites(self):
    for other in ([1, 2], [1.0], [[1]]):
      with self.assertRaises(ValueError):
        output_metrics([1], other)
    m = output_metrics([0., np.nan], [0., 1.])
    self.assertFalse(m["numerically_equal"])
    self.assertEqual(m["max_abs_err"], np.inf)
    self.assertEqual(output_metrics([np.inf], [np.inf])["max_abs_err"], 0)


if __name__ == "__main__":
  unittest.main()
