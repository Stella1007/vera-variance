# Contributing

## Development setup

From the repository root:

```bash
pip install -e ".[dev]"
pytest                 # 66 tests, offline, under a minute
ruff check src tests
```

## Guidelines

- Changes to `vera.attribution`, `vera.evidence` or `vera.explain` change
  results. If a change is intended to alter behaviour, make it opt-in (a parameter with the current behaviour as
  default) or document the effect on the paper's tables (`experiments/run_all.sh` regenerates them).
- Add a test for every bug fix and feature. Tests must run offline on the bundled synthetic ledgers;
  tests that need the public datasets go under the `slow` marker.
- Functions that use randomness take a seed or an `np.random.Generator`.
- Code is checked with `ruff` (settings in `pyproject.toml`); public functions have docstrings.

## Reporting issues

Please include the VERA version (`vera --version`), the Python version, a minimal ledger that reproduces the
problem (synthetic data is fine) and the full traceback.
