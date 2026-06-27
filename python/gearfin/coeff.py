"""Hydraulic damping and stiffness coefficients (Fortran COEFF).

See thesis Chapter 2, Equations (1) and (2) for coefficient definitions.
"""

from __future__ import annotations

import math

import numpy as np

from gearfin.types import PistonData

CON = 0.7853981
RHO = 912.0
MEW = 35.0 * 0.001


def compute_coefficients(
    y: np.ndarray,
    piston: PistonData,
    dpin: float,
    xs: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Calculate hydraulic C, K coefficients and flow/pressure outputs.

    Args:
        y: State vector [wing pos, wing vel, axle pos, axle vel].
        piston: Piston/cylinder parameters.
        dpin: Current metering pin diameter.
        xs: Current stroke (gas volume length).

    Returns:
        Tuple of (C, K, FLW) where C and K are length-2 arrays and FLW is
        [PU, PL, PS, QO].
    """
    c = np.zeros(2, dtype=float)
    k = np.zeros(2, dtype=float)
    flw = np.zeros(4, dtype=float)

    arc = CON * piston.d1rc**2
    are = CON * piston.d1re**2
    al = CON * piston.dl**2
    a_s = al - CON * piston.dpis**2
    aop = CON * piston.dop**2
    apin = CON * dpin**2
    ao = aop - apin

    c1 = 1.0
    dor = c1 * math.sqrt(ao / CON)

    vel = y[1] - y[3]

    beta = dor / piston.dl
    betac = piston.d1rc / piston.dl
    betae = piston.d1re / math.sqrt(a_s / (12.0 * CON))

    cd = 1.0 * beta**2 - 0.4813 * beta + 0.8448
    cdc = 0.95 * (0.8 * betac**2 - 0.4813 * betac + 0.8448)
    cde = 1.0 * (0.8 * betae**2 - 0.4813 * betae + 0.8448)

    als = al - a_s
    xs_safe = max(xs, 1.0e-9)
    pu = piston.pi * (piston.xsi / xs_safe) ** piston.gamma

    if vel >= 0.0:
        ar = 12.0 * arc
        e1 = ao * 0.95 * cd * math.sqrt(2.0 / (RHO * (1.0 - beta**4)))
        e2 = ar * cdc * math.sqrt(2.0 / (RHO * (1.0 - betac**4)))

        c[0] = ((als / e1) ** 2 - (a_s / e2) ** 2) * a_s - (als / e1) ** 2 * (al - ao)
        c[1] = (
            ((a_s / e2) ** 2 - (als / e1) ** 2) * (a_s - ar)
            + (als / e1) ** 2 * (al - ar)
        )
        k[0] = (a_s - al) * piston.pi * piston.xsi**piston.gamma
        k[1] = als * piston.pi * piston.xsi**piston.gamma

        pl = pu + (((al - a_s) / e1) * vel) ** 2
        ps = pl - (a_s * vel / e2) ** 2
        qo = -e1 * math.sqrt(max(pl - pu, 0.0))
    else:
        ar = 12.0 * are
        e3 = ao * 1.1 * cd * math.sqrt(2.0 / (RHO * (1.0 - beta**4)))
        e4 = ar * cde * math.sqrt(2.0 / (RHO * (1.0 - betae**4)))

        c[0] = (als / e3) ** 2 * (al - ao) + ((a_s / e4) ** 2 - (als / e3) ** 2) * a_s
        c[1] = (
            ((als / e3) ** 2 - (a_s / e4) ** 2) * (a_s - ar)
            - (als / e3) ** 2 * (al - ar)
        )
        k[0] = (a_s - al) * piston.pi * piston.xsi**piston.gamma
        k[1] = als * piston.pi * piston.xsi**piston.gamma

        pl = pu - (((al - a_s) / e3) * vel) ** 2
        ps = pl + (a_s * vel / e4) ** 2
        qo = e3 * math.sqrt(max(pu - pl, 0.0))

    flw[0] = pu
    flw[1] = pl
    flw[2] = ps
    flw[3] = qo
    return c, k, flw
