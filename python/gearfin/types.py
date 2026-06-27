"""Data types for the GEARFIN landing gear simulation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

GroundMode = Literal["landing", "runway", "am2"]
NEQ = 4


@dataclass(frozen=True)
class PinData:
    """Metering pin geometry from pin.yaml."""

    num: int
    diameters: np.ndarray
    lengths: np.ndarray
    xs_max: float


@dataclass(frozen=True)
class PistonData:
    """Piston/cylinder parameters from piston.yaml."""

    xsi: float
    pi: float
    gamma: float
    du: float
    dl: float
    d1rc: float
    d1re: float
    dop: float
    dpis: float
    mu: float
    ml: float
    fsmax: float


@dataclass(frozen=True)
class RunwayProfile:
    """Runway elevation time history."""

    time: np.ndarray
    elev: np.ndarray
    elevd: np.ndarray


@dataclass
class SimConfig:
    """Simulation control parameters."""

    dt: float = 0.00025
    lout: int = 160_000
    output_every_n_steps: int = 40
    stp: float = 9.5 / 39.37
    ground_mode: GroundMode = "runway"
    rtol: float = 1e-6
    atol: float = 1e-5
    method: str = "BDF"


@dataclass
class SimContext:
    """Runtime context passed to dynamics and integration routines."""

    pin: PinData
    piston: PistonData
    runway: RunwayProfile | None
    config: SimConfig


@dataclass
class RecordedOutputs:
    """Auxiliary variables captured at output times (FOUT equivalent)."""

    t: float
    y: np.ndarray
    ydot: np.ndarray
    frict: float
    f1: float
    f2: float
    vel: float
    fr: float
    flw: np.ndarray
    u: float
    udot: float
    kt: float
    ct: float
