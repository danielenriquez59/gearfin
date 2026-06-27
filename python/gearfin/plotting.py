"""Post-process simulation output and save plots (MATLAB gdplta.m equivalent)."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from gearfin.io import read_pin, read_piston, read_simulation_outputs

GRAV = 9.81
N_TO_LBF = 0.2248089
PA_TO_PSI = 1.450377e-4
M3S_TO_GALS = 264.172052
MS_TO_FTS = 3.28084
M_TO_IN = 39.37


@dataclass
class DerivedResults:
    """Engineering-unit time histories derived from raw .out files."""

    t: np.ndarray
    xwg: np.ndarray
    xa: np.ndarray
    vwg: np.ndarray
    va: np.ndarray
    awg_g: np.ndarray
    a_axle_g: np.ndarray
    stroke_in: np.ndarray
    u_in: np.ndarray
    relvel_fts: np.ndarray
    frict: np.ndarray
    f1: np.ndarray
    f2: np.ndarray
    fr_lbf: np.ndarray
    delta_force_lbf: np.ndarray
    pu_psi: np.ndarray
    pl_psi: np.ndarray
    ps_psi: np.ndarray
    qo_gals: np.ndarray
    kt: np.ndarray
    ct: np.ndarray


@dataclass
class ResultsSummary:
    """Peak and endpoint values for quick review."""

    t_final: float
    peak_wing_accel_g: float
    peak_axle_accel_g: float
    min_stroke_in: float
    max_stroke_in: float
    peak_pu_psi: float
    peak_pl_psi: float
    peak_ps_psi: float
    peak_flow_gals: float
    peak_tire_deflection_in: float


def derive_results(output_dir: Path, data_dir: Path) -> DerivedResults:
    """Load .out files and compute derived quantities in engineering units."""
    raw = read_simulation_outputs(output_dir)
    pin = read_pin(data_dir / "pin.yaml")
    piston = read_piston(data_dir / "piston.yaml")

    t = raw.t
    xwg = raw.y[:, 0]
    vwg = raw.y[:, 1]
    xa = raw.y[:, 2]
    va = raw.y[:, 3]

    awg = raw.tfaa[:, 2]
    a_axle = raw.tfaa[:, 3]
    frict = raw.tfaa[:, 1]

    fr = raw.check[:, 0]
    f1 = raw.check[:, 1]
    f2 = raw.check[:, 2]
    vel = raw.check[:, 3]

    pu = raw.hydr[:, 0]
    pl = raw.hydr[:, 1]
    ps = raw.hydr[:, 2]
    qo = raw.hydr[:, 3]

    u = raw.tire[:, 0]
    kt = raw.tire[:, 2]
    ct = raw.tire[:, 3]

    stroke_in = (pin.xs_max - (xwg - xa)) * M_TO_IN
    u_in = u * M_TO_IN

    return DerivedResults(
        t=t,
        xwg=xwg,
        xa=xa,
        vwg=vwg,
        va=va,
        awg_g=awg / GRAV,
        a_axle_g=a_axle / GRAV,
        stroke_in=stroke_in,
        u_in=u_in,
        relvel_fts=(vwg - va) * MS_TO_FTS,
        frict=frict,
        f1=f1,
        f2=f2,
        fr_lbf=fr * N_TO_LBF,
        delta_force_lbf=0.5 * np.abs(f1 - f2) * N_TO_LBF,
        pu_psi=pu * PA_TO_PSI,
        pl_psi=pl * PA_TO_PSI,
        ps_psi=ps * PA_TO_PSI,
        qo_gals=np.abs(qo) * M3S_TO_GALS,
        kt=kt,
        ct=ct,
    )


def summarize_results(results: DerivedResults) -> ResultsSummary:
    """Extract peak values from derived time histories."""
    tire_deflection_in = (results.xa + results.u_in / M_TO_IN) * M_TO_IN
    return ResultsSummary(
        t_final=float(results.t[-1]),
        peak_wing_accel_g=float(np.max(np.abs(results.awg_g))),
        peak_axle_accel_g=float(np.max(np.abs(results.a_axle_g))),
        min_stroke_in=float(np.min(results.stroke_in)),
        max_stroke_in=float(np.max(results.stroke_in)),
        peak_pu_psi=float(np.max(results.pu_psi)),
        peak_pl_psi=float(np.max(results.pl_psi)),
        peak_ps_psi=float(np.max(results.ps_psi)),
        peak_flow_gals=float(np.max(results.qo_gals)),
        peak_tire_deflection_in=float(np.max(tire_deflection_in)),
    )


def save_plots(results: DerivedResults, plots_dir: Path) -> list[Path]:
    """Generate and save the standard GEARFIN result plots."""
    plots_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    saved.append(_plot_overview(results, plots_dir / "overview.png"))
    saved.append(_plot_relative_velocity(results, plots_dir / "relative_velocity.png"))
    saved.append(_plot_friction_forces(results, plots_dir / "friction_forces.png"))
    saved.append(_plot_pressures(results, plots_dir / "pressures.png"))
    saved.append(_plot_flow_rate(results, plots_dir / "flow_rate.png"))
    saved.append(_plot_positions(results, plots_dir / "positions.png"))
    saved.append(_plot_tire(results, plots_dir / "tire_forces.png"))

    return saved


def save_summary(summary: ResultsSummary, output_dir: Path) -> Path:
    """Write a JSON summary of peak simulation results."""
    path = output_dir / "summary.json"
    path.write_text(json.dumps(asdict(summary), indent=2), encoding="utf-8")
    return path


def plot_results(output_dir: Path, data_dir: Path) -> tuple[DerivedResults, ResultsSummary, list[Path]]:
    """Load outputs, derive quantities, save plots and summary to output_dir."""
    results = derive_results(output_dir, data_dir)
    summary = summarize_results(results)
    plots_dir = output_dir / "plots"
    saved_plots = save_plots(results, plots_dir)
    save_summary(summary, output_dir)
    return results, summary, saved_plots


def _plot_overview(results: DerivedResults, path: Path) -> Path:
    """Wing/gear acceleration and stroke remaining (gdplta.m primary figure)."""
    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)

    axes[0].plot(results.t, results.awg_g, color="goldenrod", linewidth=1.2)
    axes[0].set_ylabel("Wing/gear accel. (g)")
    axes[0].set_title("Wing/Gear Acceleration vs. Time")
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(results.t, results.stroke_in, label="Stroke remaining", linewidth=1.2)
    axes[1].plot(
        results.t,
        results.u_in,
        "--",
        label="Input displacement",
        linewidth=1.2,
    )
    axes[1].set_xlabel("Time (s)")
    axes[1].set_ylabel("Stroke / input (in)")
    axes[1].set_title("Stroke Remaining vs. Time")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def _plot_relative_velocity(results: DerivedResults, path: Path) -> Path:
    """Relative velocity between upper and lower masses."""
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(results.t, results.relvel_fts, color="goldenrod", linewidth=1.2)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Relative velocity (ft/s)")
    ax.set_title("Relative Velocity vs. Time")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def _plot_friction_forces(results: DerivedResults, path: Path) -> Path:
    """Stick threshold and half the relative force imbalance."""
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(results.t, results.delta_force_lbf, label=r"$\frac{1}{2}|F_1 - F_2|$", linewidth=1.2)
    ax.plot(results.t, results.fr_lbf, "--", label="Peak friction force", linewidth=1.2)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Force (lbf)")
    ax.set_title("Relative Force and Friction Threshold vs. Time")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def _plot_pressures(results: DerivedResults, path: Path) -> Path:
    """Pneumatic and hydraulic pressures."""
    fig, axes = plt.subplots(3, 1, figsize=(10, 9), sharex=True)

    axes[0].plot(results.t, results.pu_psi, linewidth=1.2)
    axes[0].set_ylabel("Pressure (psi)")
    axes[0].set_title("Nitrogen (Upper) Pressure vs. Time")
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(results.t, results.pl_psi, color="tab:orange", linewidth=1.2)
    axes[1].set_ylabel("Pressure (psi)")
    axes[1].set_title("Fluid Pressure Above Piston vs. Time")
    axes[1].grid(True, alpha=0.3)

    axes[2].plot(results.t, results.ps_psi, color="tab:green", linewidth=1.2)
    axes[2].set_xlabel("Time (s)")
    axes[2].set_ylabel("Pressure (psi)")
    axes[2].set_title("Fluid Pressure in Snubber vs. Time")
    axes[2].grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def _plot_flow_rate(results: DerivedResults, path: Path) -> Path:
    """Main orifice volumetric flow rate."""
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(results.t, results.qo_gals, linewidth=1.2)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Flow rate (gal/s)")
    ax.set_title("Flow Through Main Orifice vs. Time")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def _plot_positions(results: DerivedResults, path: Path) -> Path:
    """Wing/gear and axle vertical positions."""
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(results.t, results.xwg, label="Wing/gear", linewidth=1.2)
    ax.plot(results.t, results.xa, label="Axle", linewidth=1.2)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Position (m)")
    ax.set_title("Mass Positions vs. Time")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def _plot_tire(results: DerivedResults, path: Path) -> Path:
    """Tire stiffness and damping coefficients."""
    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    axes[0].plot(results.t, results.kt, linewidth=1.2)
    axes[0].set_ylabel(r"$K_T$ (N/m)")
    axes[0].set_title("Tire Stiffness vs. Time")
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(results.t, results.ct, color="tab:orange", linewidth=1.2)
    axes[1].set_xlabel("Time (s)")
    axes[1].set_ylabel(r"$C_T$ (N·s/m)")
    axes[1].set_title("Tire Damping vs. Time")
    axes[1].grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path
