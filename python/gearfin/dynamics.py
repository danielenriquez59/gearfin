"""Equations of motion for landing gear (Fortran F / FOUT merged)."""

from __future__ import annotations

import math

import numpy as np

from gearfin.coeff import compute_coefficients
from gearfin.metpin import metering_pin_diameter, stroke_from_state
from gearfin.types import NEQ, RecordedOutputs, RunwayProfile, SimContext

GRAV = 9.81
DEL = 0.0009
FR_STICK = 2740.0 * 4.44822
CT = 5000.0


def rhs(t: float, y: np.ndarray, ctx: SimContext) -> np.ndarray:
    """Compute state derivatives (SUBROUTINE F equivalent)."""
    ydot, _ = _evaluate_physics(t, y, ctx)
    return ydot


def evaluate_and_record(t: float, y: np.ndarray, ctx: SimContext) -> RecordedOutputs:
    """Evaluate physics and capture output variables (FOUT equivalent)."""
    ydot, aux = _evaluate_physics(t, y, ctx)
    return RecordedOutputs(
        t=t,
        y=y.copy(),
        ydot=ydot.copy(),
        frict=aux["frict"],
        f1=aux["f1"],
        f2=aux["f2"],
        vel=aux["vel"],
        fr=aux["fr"],
        flw=aux["flw"].copy(),
        u=aux["u"],
        udot=aux["udot"],
        kt=aux["kt"],
        ct=aux["ct"],
    )


def _evaluate_physics(
    t: float,
    y: np.ndarray,
    ctx: SimContext,
) -> tuple[np.ndarray, dict]:
    """Shared physics kernel for rhs and output recording."""
    piston = ctx.piston
    pin = ctx.pin
    mu = piston.mu
    ml = piston.ml
    gamma = piston.gamma
    stp = ctx.config.stp

    xs = max(stroke_from_state(y, pin), 1.0e-9)
    dpin, _ = metering_pin_diameter(y, pin)
    c, k, flw = compute_coefficients(y, piston, dpin, xs)

    u, udot = _ground_excitation(t, ctx)

    deflection = y[2] + u
    kt = (
        -252.0 * (39.37 * deflection) ** 2
        + 1397.0 * deflection * 39.37
        + 4267.0
    ) * (39.37 * 4.4482)

    ftk = 1.0 * kt * deflection + 130.0 * 4.4482
    ftc = CT * (y[3] + udot)
    if deflection < 0.0:
        ftk = 0.0
        ftc = 0.0
    ft = ftc + ftk

    lift = 0.0
    vel = y[1] - y[3]

    f1 = mu * GRAV - lift + c[0] * vel**2 + k[0] * (1.0 / xs) ** gamma
    f2 = ml * GRAV + c[1] * vel**2 + k[1] * (1.0 / xs) ** gamma - ft

    temp = 400.0
    frict = (-0.0 - math.tanh(vel / 0.008)) * temp * 4.4482
    fr = FR_STICK
    delta = abs(f1 - f2)
    fstick = 0.0

    ydot = np.zeros(NEQ, dtype=float)

    if delta < fr and abs(vel) < DEL:
        f1 = mu * GRAV - lift + k[0] * (1.0 / xs) ** gamma
        f2 = ml * GRAV + k[1] * (1.0 / xs) ** gamma - ft
        fstick = (ml * f1 - mu * f2) / (mu + ml)
        ydot[0] = y[1]
        ydot[1] = f1 / mu - fstick / mu
        ydot[2] = y[3]
        ydot[3] = f2 / ml + fstick / ml
    else:
        ydot[0] = y[1]
        ydot[1] = f1 / mu + frict / mu
        ydot[2] = y[3]
        ydot[3] = f2 / ml - frict / ml

    if deflection < 0.0 and xs > pin.xs_max:
        ydot[0] = y[1]
        ydot[1] = f1 / mu - fstick / mu
        ydot[2] = y[1]
        ydot[3] = f2 / ml + fstick / ml

    aux = {
        "frict": frict,
        "f1": f1,
        "f2": f2,
        "vel": vel,
        "fr": fr,
        "flw": flw,
        "u": u,
        "udot": udot,
        "kt": kt,
        "ct": CT,
    }
    return ydot, aux


def _ground_excitation(t: float, ctx: SimContext) -> tuple[float, float]:
    """Compute tire ground input U and UDOT based on ground mode."""
    mode = ctx.config.ground_mode
    if mode == "landing":
        return 0.0, 0.0
    if mode == "runway":
        return _runway_excitation(t, ctx.runway)
    if mode == "am2":
        return _am2_excitation(t)
    raise ValueError(f"Unknown ground mode: {mode}")


def _runway_excitation(t: float, runway: RunwayProfile | None) -> tuple[float, float]:
    """Linearly interpolate runway elevation profile."""
    if runway is None or len(runway.time) == 0:
        return 0.0, 0.0

    if t >= runway.time[-1]:
        return float(runway.elev[-1]), float(runway.elevd[-1])

    u = 0.0
    udot = 0.0
    for i in range(len(runway.time) - 1):
        t0 = runway.time[i]
        t1 = runway.time[i + 1]
        if t >= t0 and t < t1:
            elvl = runway.elev[i]
            elvu = runway.elev[i + 1]
            elld = runway.elevd[i]
            elud = runway.elevd[i + 1]
            frac = (t - t0) / (t1 - t0)
            u = (elvu - elvl) * frac + elvl
            udot = (elud - elld) * frac + elld
            break
    return u, udot


def _am2_excitation(t: float) -> tuple[float, float]:
    """Piecewise AM-2 repair mat bump profile at 20 knots taxi speed."""
    taxispd = 20.0 * 0.5144444
    aa = 15.0 * 0.3048
    bb = aa + 4.0 * 0.3048
    cc = bb + 70.0 * 0.3048
    dd = cc + 4.0 * 0.3048
    hgt = 1.5 / 39.37
    x = taxispd * t

    if x < aa or x > dd:
        return 0.0, 0.0
    if aa <= x <= bb:
        u = hgt * (x - aa) / (bb - aa)
        udot = hgt * taxispd / (bb - aa)
        return u, udot
    if bb < x < cc:
        return hgt, 0.0
    if cc <= x <= dd:
        u = -hgt * (x - cc) / (dd - cc) + hgt
        udot = -hgt * taxispd / (dd - cc)
        return u, udot
    return 0.0, 0.0
