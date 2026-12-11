import pytest

from viva_reaction_transport import kernels


@pytest.fixture(autouse=True)
def _clean_kernel_registry():
    snap = dict(kernels._REGISTRY)
    yield
    kernels._REGISTRY.clear()
    kernels._REGISTRY.update(snap)
