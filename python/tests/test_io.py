"""Unit tests for YAML input loading."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from gearfin.io import (
    read_initial_conditions,
    read_pin,
    read_piston,
    read_runway,
)

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


class TestYamlIO(unittest.TestCase):
    """Tests for pin.yaml, piston.yaml, ic.yaml, and runway YAML loading."""

    def test_pin_values_match_thesis_sample(self) -> None:
        """Pin geometry matches A-6 Intruder sample from thesis A.3."""
        pin = read_pin(DATA_DIR / "pin.yaml")
        self.assertEqual(pin.num, 6)
        self.assertAlmostEqual(pin.xs_max, 0.383286)
        self.assertAlmostEqual(pin.diameters[0], 0.0133604)
        self.assertAlmostEqual(pin.lengths[-1], -0.0254)

    def test_piston_values_match_thesis_sample(self) -> None:
        """Piston parameters match thesis A.3 sample."""
        piston = read_piston(DATA_DIR / "piston.yaml")
        self.assertAlmostEqual(piston.mu, 4139.8841)
        self.assertAlmostEqual(piston.ml, 145.1)
        self.assertAlmostEqual(piston.gamma, 1.1)

    def test_initial_conditions_order(self) -> None:
        """IC vector is [wing pos, wing vel, axle pos, axle vel]."""
        y0 = read_initial_conditions(DATA_DIR / "ic.yaml")
        np.testing.assert_allclose(y0, [0.3164, 0.0, 0.04045, 0.0])

    def test_runway_profile_points(self) -> None:
        """Runway YAML loads ordered time/elevation series."""
        runway = read_runway(DATA_DIR / "test.yaml")
        self.assertEqual(len(runway.time), 10)
        self.assertAlmostEqual(runway.time[0], 0.0)
        self.assertAlmostEqual(runway.elev[0], -0.021399094)

    def test_missing_required_key_raises(self) -> None:
        """Incomplete piston YAML reports missing keys."""
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad_piston.yaml"
            path.write_text("initial_gas_length: 0.1\n", encoding="utf-8")
            with self.assertRaises(ValueError) as ctx:
                read_piston(path)
            self.assertIn("missing required keys", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
