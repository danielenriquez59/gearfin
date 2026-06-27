"""Unit tests for GEARFIN physics modules."""

from __future__ import annotations

import unittest

import numpy as np

from gearfin.coeff import compute_coefficients
from gearfin.io import read_pin, read_piston
from gearfin.metpin import metering_pin_diameter
from gearfin.types import PinData
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


class TestMetpin(unittest.TestCase):
    """Tests for metering pin diameter interpolation."""

    def setUp(self) -> None:
        self.pin = read_pin(DATA_DIR / "pin.yaml")

    def test_at_max_stroke_uses_last_diameter(self) -> None:
        """Below the final segment, dpin defaults to the last diameter."""
        y = np.array([0.5, 0.0, 0.0, 0.0])
        dpin, xs = metering_pin_diameter(y, self.pin)
        self.assertLess(xs, self.pin.lengths[-1])
        self.assertAlmostEqual(dpin, self.pin.diameters[-1])

    def test_interpolation_in_first_segment(self) -> None:
        """Diameter linearly interpolates between segment boundaries."""
        xs_target = 0.4
        y = np.array([0.0, 0.0, xs_target - self.pin.xs_max, 0.0])
        dpin, xs = metering_pin_diameter(y, self.pin)
        self.assertAlmostEqual(xs, xs_target, places=6)
        d0 = self.pin.diameters[0]
        d1 = self.pin.diameters[1]
        l0 = self.pin.lengths[0]
        l1 = self.pin.lengths[1]
        expected = d0 + (d1 - d0) * (l0 - xs_target) / (l0 - l1)
        self.assertAlmostEqual(dpin, expected, places=8)


class TestCoeff(unittest.TestCase):
    """Tests for hydraulic coefficient calculation."""

    def setUp(self) -> None:
        self.piston = read_piston(DATA_DIR / "piston.yaml")

    def test_compression_branch_positive_vel(self) -> None:
        """Compression branch produces finite C, K, and pressures for VEL >= 0."""
        y = np.array([0.0, 0.1, 0.0, 0.0])
        dpin = 0.02
        xs = 0.0889
        c, k, flw = compute_coefficients(y, self.piston, dpin, xs)
        self.assertTrue(np.all(np.isfinite(c)))
        self.assertTrue(np.all(np.isfinite(k)))
        self.assertTrue(np.all(np.isfinite(flw)))
        self.assertGreater(flw[0], 0.0)

    def test_extension_branch_negative_vel(self) -> None:
        """Extension branch produces finite coefficients for VEL < 0."""
        y = np.array([0.0, 0.0, 0.0, 0.1])
        dpin = 0.02
        xs = 0.0889
        c, k, flw = compute_coefficients(y, self.piston, dpin, xs)
        self.assertTrue(np.all(np.isfinite(c)))
        self.assertTrue(np.all(np.isfinite(k)))
        self.assertTrue(np.all(np.isfinite(flw)))


if __name__ == "__main__":
    unittest.main()
