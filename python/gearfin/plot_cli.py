"""Standalone CLI for plotting existing simulation output."""

from __future__ import annotations

import argparse
from pathlib import Path

from gearfin.plotting import plot_results


def main() -> None:
    """Generate plots and summary from existing .out files."""
    parser = argparse.ArgumentParser(
        description="Plot GEARFIN simulation results from .out files"
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("output"),
        help="Directory containing .out files (plots saved to output-dir/plots/)",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "data",
        help="Directory containing pin.yaml and piston.yaml for unit conversion",
    )
    args = parser.parse_args()

    _, summary, saved = plot_results(args.output_dir, args.data_dir)
    print(f"Summary written to {args.output_dir / 'summary.json'}")
    print(f"Saved {len(saved)} plots to {args.output_dir / 'plots'}/")
    print(
        f"Peak wing accel: {summary.peak_wing_accel_g:.2f} g | "
        f"Stroke range: {summary.min_stroke_in:.2f}–{summary.max_stroke_in:.2f} in"
    )


if __name__ == "__main__":
    main()
