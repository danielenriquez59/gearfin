"""Main simulation driver using scipy.integrate.solve_ivp."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp

from gearfin.dynamics import evaluate_and_record, rhs
from gearfin.io import (
    read_initial_conditions,
    read_pin,
    read_piston,
    read_runway,
    write_outputs,
)
from gearfin.types import SimConfig, SimContext


def run_simulation(
    data_dir: Path,
    output_dir: Path,
    *,
    runway_file: str = "test.yaml",
    ic_file: str = "ic.yaml",
    config: SimConfig | None = None,
) -> None:
    """Load inputs, integrate the equations of motion, and write output files.

    Args:
        data_dir: Directory containing pin.yaml, piston.yaml, ic.yaml, and runway file.
        output_dir: Directory where .out files will be written.
        runway_file: Name of the runway profile file within data_dir.
        ic_file: Name of the initial conditions file within data_dir.
        config: Simulation configuration; uses defaults if None.
    """
    if config is None:
        config = SimConfig()

    pin = read_pin(data_dir / "pin.yaml")
    piston = read_piston(data_dir / "piston.yaml")
    y0 = read_initial_conditions(data_dir / ic_file)

    runway = None
    if config.ground_mode == "runway":
        runway = read_runway(data_dir / runway_file)

    ctx = SimContext(pin=pin, piston=piston, runway=runway, config=config)

    t_final = config.dt * config.lout
    output_interval = config.dt * config.output_every_n_steps
    t_eval = np.arange(0.0, t_final + output_interval * 0.5, output_interval)

    sol = solve_ivp(
        fun=lambda t, y: rhs(t, y, ctx),
        t_span=(0.0, t_final),
        y0=y0,
        method=config.method,
        t_eval=t_eval,
        rtol=config.rtol,
        atol=config.atol,
    )

    if not sol.success:
        raise RuntimeError(f"Integration failed: {sol.message}")

    records = [
        evaluate_and_record(float(t), sol.y[:, i], ctx)
        for i, t in enumerate(sol.t)
    ]
    write_outputs(output_dir, records)
