"""CLI entry point for GEARFIN simulation."""

from __future__ import annotations

import argparse
from pathlib import Path

from gearfin.simulation import run_simulation
from gearfin.types import SimConfig


def main() -> None:
    """Parse arguments and run the landing gear simulation."""
    parser = argparse.ArgumentParser(
        description="GEARFIN landing gear dynamics simulation"
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "data",
        help="Directory containing input YAML files",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("output"),
        help="Directory for output .out files and plots",
    )
    parser.add_argument(
        "--runway",
        default="test.yaml",
        help="Runway profile filename within data-dir",
    )
    parser.add_argument(
        "--ic",
        default="ic.yaml",
        help="Initial conditions filename within data-dir",
    )
    parser.add_argument(
        "--ground-mode",
        choices=["landing", "runway", "am2"],
        default="runway",
        help="Ground excitation mode",
    )
    parser.add_argument(
        "--dt",
        type=float,
        default=0.00025,
        help="Integration time step (seconds)",
    )
    parser.add_argument(
        "--lout",
        type=int,
        default=160_000,
        help="Number of integration steps (total time = dt * lout)",
    )
    parser.add_argument(
        "--method",
        default="BDF",
        help="solve_ivp integration method",
    )
    parser.add_argument(
        "--plot",
        action="store_true",
        help="Generate plots and summary.json after simulation",
    )
    parser.add_argument(
        "--plot-only",
        action="store_true",
        help="Skip simulation; plot existing output in output-dir",
    )
    args = parser.parse_args()

    if args.plot_only:
        from gearfin.plotting import plot_results

        _, summary, saved = plot_results(args.output_dir, args.data_dir)
        print(f"Saved {len(saved)} plots to {args.output_dir / 'plots'}/")
        print(f"Summary: peak wing accel {summary.peak_wing_accel_g:.2f} g")
        return

    config = SimConfig(
        dt=args.dt,
        lout=args.lout,
        ground_mode=args.ground_mode,  # type: ignore[arg-type]
        method=args.method,
    )

    run_simulation(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        runway_file=args.runway,
        ic_file=args.ic,
        config=config,
    )
    print(f"Simulation complete. Output written to {args.output_dir}")

    if args.plot:
        from gearfin.plotting import plot_results

        _, summary, saved = plot_results(args.output_dir, args.data_dir)
        print(f"Saved {len(saved)} plots to {args.output_dir / 'plots'}/")
        print(f"Summary written to {args.output_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
