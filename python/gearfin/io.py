"""Load simulation input YAML files and output files written by GEARFIN."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

from gearfin.types import PinData, PistonData, RecordedOutputs, RunwayProfile

OUT_FMT = "{:14.4E} {:14.4E} {:14.4E} {:14.4E}\n"


@dataclass
class SimulationOutputs:
    """Parsed time histories from the five .out files."""

    t: np.ndarray
    y: np.ndarray
    tfaa: np.ndarray
    check: np.ndarray
    hydr: np.ndarray
    tire: np.ndarray


def read_pin(path: Path) -> PinData:
    """Read metering pin geometry from pin.yaml."""
    data = _load_yaml(path)
    num = int(data["num_segments"])
    diameters = np.array(data["diameters"], dtype=float)
    lengths = np.array(data["segment_lengths"], dtype=float)
    if len(diameters) != num or len(lengths) != num:
        raise ValueError(
            f"{path.name}: expected {num} diameters and segment_lengths, "
            f"got {len(diameters)} and {len(lengths)}"
        )
    return PinData(
        num=num,
        diameters=diameters,
        lengths=lengths,
        xs_max=float(data["max_stroke"]),
    )


def read_piston(path: Path) -> PistonData:
    """Read piston/cylinder parameters from piston.yaml."""
    data = _load_yaml(path)
    required = (
        "initial_gas_length",
        "initial_charge_pressure",
        "polytropic_exponent",
        "upper_chamber_diameter",
        "main_cylinder_bore_diameter",
        "snubber_hole_diameter_compression",
        "snubber_hole_diameter_extension",
        "orifice_plate_hole_diameter",
        "piston_shaft_diameter",
        "upper_mass",
        "lower_mass",
        "max_seal_sticking_friction",
    )
    _require_keys(path, data, required)
    return PistonData(
        xsi=float(data["initial_gas_length"]),
        pi=float(data["initial_charge_pressure"]),
        gamma=float(data["polytropic_exponent"]),
        du=float(data["upper_chamber_diameter"]),
        dl=float(data["main_cylinder_bore_diameter"]),
        d1rc=float(data["snubber_hole_diameter_compression"]),
        d1re=float(data["snubber_hole_diameter_extension"]),
        dop=float(data["orifice_plate_hole_diameter"]),
        dpis=float(data["piston_shaft_diameter"]),
        mu=float(data["upper_mass"]),
        ml=float(data["lower_mass"]),
        fsmax=float(data["max_seal_sticking_friction"]),
    )


def read_initial_conditions(path: Path) -> np.ndarray:
    """Read the four-state initial condition vector from ic.yaml."""
    data = _load_yaml(path)
    required = (
        "wing_displacement",
        "wing_velocity",
        "axle_displacement",
        "axle_velocity",
    )
    _require_keys(path, data, required)
    return np.array(
        [
            float(data["wing_displacement"]),
            float(data["wing_velocity"]),
            float(data["axle_displacement"]),
            float(data["axle_velocity"]),
        ],
        dtype=float,
    )


def read_runway(path: Path) -> RunwayProfile:
    """Read runway elevation profile from a YAML file."""
    data = _load_yaml(path)
    points = data.get("points")
    if not points:
        raise ValueError(f"{path.name}: expected a non-empty 'points' list")
    time = np.array([float(p["time"]) for p in points], dtype=float)
    elev = np.array([float(p["elevation"]) for p in points], dtype=float)
    elevd = np.array([float(p["elevation_rate"]) for p in points], dtype=float)
    return RunwayProfile(time=time, elev=elev, elevd=elevd)


def read_simulation_outputs(output_dir: Path) -> SimulationOutputs:
    """Load the five Fortran-format output files from a simulation run."""
    return SimulationOutputs(
        y=_read_out_matrix(output_dir / "y.out"),
        tfaa=_read_out_matrix(output_dir / "tfaa.out"),
        check=_read_out_matrix(output_dir / "check.out"),
        hydr=_read_out_matrix(output_dir / "hydr.out"),
        tire=_read_out_matrix(output_dir / "tire.out"),
        t=_read_out_matrix(output_dir / "tfaa.out")[:, 0],
    )


def write_outputs(output_dir: Path, records: list[RecordedOutputs]) -> None:
    """Write the five Fortran-compatible output files."""
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "y": output_dir / "y.out",
        "tfaa": output_dir / "tfaa.out",
        "check": output_dir / "check.out",
        "hydr": output_dir / "hydr.out",
        "tire": output_dir / "tire.out",
    }
    with (
        paths["y"].open("w", encoding="ascii") as y_out,
        paths["tfaa"].open("w", encoding="ascii") as tfaa_out,
        paths["check"].open("w", encoding="ascii") as check_out,
        paths["hydr"].open("w", encoding="ascii") as hydr_out,
        paths["tire"].open("w", encoding="ascii") as tire_out,
    ):
        for rec in records:
            y_out.write(OUT_FMT.format(rec.y[0], rec.y[1], rec.y[2], rec.y[3]))
            tfaa_out.write(
                OUT_FMT.format(rec.t, rec.frict, rec.ydot[1], rec.ydot[3])
            )
            check_out.write(OUT_FMT.format(rec.fr, rec.f1, rec.f2, rec.vel))
            hydr_out.write(
                OUT_FMT.format(rec.flw[0], rec.flw[1], rec.flw[2], rec.flw[3])
            )
            tire_out.write(OUT_FMT.format(rec.u, rec.udot, rec.kt, rec.ct))


def _load_yaml(path: Path) -> dict:
    """Parse a YAML input file."""
    if not path.exists():
        raise FileNotFoundError(f"Missing input file: {path}")
    with path.open(encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"{path.name}: expected a YAML mapping at the top level")
    return data


def _require_keys(path: Path, data: dict, keys: tuple[str, ...]) -> None:
    """Raise if any required keys are missing from a YAML mapping."""
    missing = [key for key in keys if key not in data]
    if missing:
        raise ValueError(f"{path.name}: missing required keys: {', '.join(missing)}")


def _read_out_matrix(path: Path) -> np.ndarray:
    """Load a whitespace-delimited output file with four columns per row."""
    if not path.exists():
        raise FileNotFoundError(f"Missing simulation output: {path}")
    return np.loadtxt(path)
