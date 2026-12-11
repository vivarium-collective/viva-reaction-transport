# viva-reaction-transport

Model-agnostic reaction-transport ODE engine, packaged as process-bigraph
Processes/Steps. MIT licensed.

Status: scaffold (0.0.1). Spec loader, flux-kernel registry, transport
operators and solver are added in later releases.

## Development

```bash
uv sync --extra dev
uv run pytest -q
```

Note: `engine-core` is not on PyPI; `pyproject.toml` points `[tool.uv.sources]`
at a local checkout. Adjust the path for your machine.
