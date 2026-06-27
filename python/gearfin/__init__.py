"""GEARFIN landing gear dynamics simulation."""

from gearfin.simulation import run_simulation

__all__ = ["run_simulation"]


def plot_results(*args, **kwargs):
    """Lazy import so simulation works without matplotlib installed."""
    from gearfin.plotting import plot_results as _plot_results

    return _plot_results(*args, **kwargs)
