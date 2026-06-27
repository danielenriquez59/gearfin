"""Metering pin diameter interpolation (Fortran METPIN)."""

from __future__ import annotations

import numpy as np

from gearfin.types import PinData


def metering_pin_diameter(y: np.ndarray, pin: PinData) -> tuple[float, float]:
    """Return metering pin diameter and stroke for the current state.

    Linearly interpolates between pin segment diameters D(n) and lengths
    LNG(n) to determine DPIN at stroke XS.

    Args:
        y: State vector [wing pos, wing vel, axle pos, axle vel].
        pin: Metering pin geometry from pin.yaml.

    Returns:
        Tuple of (dpin, xs) where xs is remaining stroke and dpin is pin diameter.
    """
    xs = pin.xs_max - y[0] + y[2]
    dpin = float(pin.diameters[-1])

    for i in range(pin.num - 1):
        lng_i = pin.lengths[i]
        lng_ip1 = pin.lengths[i + 1]
        if xs < lng_i and xs > lng_ip1:
            d_i = pin.diameters[i]
            d_ip1 = pin.diameters[i + 1]
            dpin = d_i + (d_ip1 - d_i) * (lng_i - xs) / (lng_i - lng_ip1)
            break

    return dpin, xs


def stroke_from_state(y: np.ndarray, pin: PinData) -> float:
    """Compute stroke XS used by the F subroutine before METPIN."""
    return pin.xs_max + y[2] - y[0]
