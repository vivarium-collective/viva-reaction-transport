"""Custom bigraph-schema types for viva-reaction-transport.

None are needed: ports carry plain numpy arrays under the built-in ``node`` type
(column state ``(n_depths, n_state)``, trajectories ``(n_t, n_depths, n_state)``),
so this stays a no-op hook rather than inventing types.
"""


def register_types(core):
    """Register custom types into ``core`` (currently none)."""
    return core
