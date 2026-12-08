# Contributing to Orchestree

Thanks for helping. Bug reports, fixes and small focused features are all welcome. For a larger change, open an issue first so we can agree on the shape before you write it.

## Set up

You need [uv](https://docs.astral.sh/uv/) and `make`. uv installs a suitable Python if you don't have one.

```bash
git clone https://github.com/twumasimb/orchestree.git
cd orchestree
make install        # creates .venv with the package and the test, lint and typing tools
```

## Commands

| Command | What it does |
|---|---|
| `make test` | Unit tests. Offline: no model calls, no API key. |
| `make lint` | `ruff check` on `src` and `tests`. |
| `make format` | Applies the fixes ruff can make on its own. |
| `make type` | `pyright` on `src`. |
| `make check` | Lint, type check and unit tests: what CI runs. |
| `make integration_tests` | Live tests against a real model. Skipped unless its API key is set. |

The live tests use `claude-haiku-5-5` by default. Pick another model with `ORCHESTREE_TEST_MODEL`:

```bash
export ANTHROPIC_API_KEY=...
make integration_tests

ORCHESTREE_TEST_MODEL=gemini/gemini-3.5-flash-lite GEMINI_API_KEY=... make integration_tests
```

## Layout

```
src/orchestree/          the library
tests/unit_tests/        offline tests; stub `completion` where a model would be called
tests/integration_tests/ live tests; keep them few and cheap
```

## Pull requests

- One change per pull request, with a unit test that fails without it.
- Unit tests must not call a model. Stub the call the way `tests/unit_tests/test_agent.py` does.
- Don't name a module or subpackage after a standard-library module (`types`, `logging`, `email`, ...). `test_module_names.py` checks this.
- Run `make check` before you push. CI runs the same commands on Python 3.10 to 3.13.
- Optional: `uvx pre-commit install` runs the lint hooks on every commit.

## Reporting a vulnerability

Don't open a public issue. See [SECURITY.md](SECURITY.md).
