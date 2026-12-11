"""Model-agnostic reaction-transport ODE engine."""

__version__ = "0.0.1"

# Concentration floor used to avoid division by / log of zero in flux kernels.
EPS_CONC = 1e-12

__all__ = ["__version__", "EPS_CONC"]
