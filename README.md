# GEARFIN

Numerical simulation of oleo-pneumatic landing gear with hydraulic metering, snubber orifices, and tire contact. The model integrates the time-domain equations of motion for drop-test (touchdown) and taxi/rollout cases driven by runway elevation profiles.

## Source

"A method of landing gear and modeling and simulation with experimental validation"  
James N. Daniel

George Washington University  
Joint Institute for the Advancement of Flight Sciences  
MS 269, NASA LaRC  
Hampton, VA 23681-0001

## Repository layout

```
GEARFIN/
├── docs/                  Theory manual (LaTeX)
├── python/
│   ├── gearfin/           Python reimplementation of gearfin.f
│   ├── data/              Input YAML files (formerly .dat)
│   ├── tests/
│   └── requirements.txt
└── README.md
```

The Python port replaces the original Fortran integrators (`DDRIV2`, `RKF4`) with `scipy.integrate.solve_ivp` while preserving the same right-hand side and auxiliary physics (`METPIN`, `COEFF`). See `docs/gearfin_theory_manual.tex` for governing equations and methodology.

## Quick start

From the repository root:

```bash
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # macOS / Linux

pip install -r python/requirements.txt
python -m gearfin --plot
```

This runs the default runway case using inputs in `python/data/` and writes results to `python/output/`. Add `--plot` to generate time-history plots and `summary.json`.

Run from the `python/` directory, or pass explicit paths:

```bash
cd python
python -m gearfin --data-dir data --output-dir output_runway --ground-mode runway --plot
```

## Input files

All inputs live in `python/data/` as YAML:

| File | Purpose |
|------|---------|
| `pin.yaml` | Metering pin geometry (segment diameters, lengths, max stroke) |
| `piston.yaml` | Piston/cylinder parameters (gas charge, bore diameters, masses, friction) |
| `ic.yaml` | Initial state `[wing displacement, wing velocity, axle displacement, axle velocity]` |
| `test.yaml` | Runway elevation profile as `(time, elevation, elevation_rate)` points |

## Ground modes

| Mode | Description |
|------|-------------|
| `runway` | Taxi/rollout using a runway profile file (default) |
| `landing` | Drop-test / touchdown without runway profile |
| `am2` | Alternate ground excitation mode |

Select with `--ground-mode`.

## Output files

Each run writes five time-history files to the output directory:

| File | Contents |
|------|----------|
| `y.out` | State vector (wing and axle displacement/velocity) |
| `tfaa.out` | Tire contact force and auxiliary forces |
| `hydr.out` | Hydraulic pressures and flows |
| `tire.out` | Tire stiffness and damping |
| `check.out` | Consistency / diagnostic quantities |

With `--plot`, PNG plots are saved under `output/plots/` and a `summary.json` records peak wing acceleration, stroke range, and related metrics.

Re-plot existing output without re-running the simulation:

```bash
python -m gearfin --plot-only --output-dir output
# or
python -m gearfin.plot_cli --output-dir output
```

## Common CLI options

```
--data-dir PATH       Input YAML directory (default: python/data)
--output-dir PATH     Output directory (default: output)
--runway FILE         Runway profile filename (default: test.yaml)
--ic FILE             Initial conditions filename (default: ic.yaml)
--ground-mode MODE    landing | runway | am2 (default: runway)
--dt SECONDS          Integration time step (default: 0.00025)
--lout N              Number of steps; total time = dt × lout (default: 160000)
--method METHOD       solve_ivp method (default: BDF)
--plot                Generate plots after simulation
--plot-only           Plot existing .out files; skip simulation
```

## Tests

```bash
cd python
python -m pytest tests/
```

## Documentation

Build the theory manual from `docs/`:

```bash
cd docs
pdflatex gearfin_theory_manual.tex
```

The manual covers the state vector, hydraulic and tire models, metering-pin logic, and the numerical integration strategy used by both the original Fortran and this Python implementation.
