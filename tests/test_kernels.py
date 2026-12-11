import pytest

from viva_reaction_transport.kernels import get_kernel, register_kernel


def test_register_and_get():
    @register_kernel("k1")
    def k(y, p, env, spec):
        return y[:, :1] * 0

    assert get_kernel("k1") is k


def test_get_unknown_lists_available():
    with pytest.raises(ValueError) as e:
        get_kernel("nope")
    assert "nope" in str(e.value) and "available" in str(e.value).lower()


def test_duplicate_registration_is_rejected():
    @register_kernel("dup")
    def a(y, p, env, spec): ...

    with pytest.raises(ValueError):

        @register_kernel("dup")
        def b(y, p, env, spec): ...
