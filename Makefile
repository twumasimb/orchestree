.PHONY: help install test integration_tests lint format type check

.DEFAULT_GOAL := help

help: ## Show the available commands
	@grep -E '^[a-z_]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  make %-18s %s\n", $$1, $$2}'

install: ## Create .venv and install the package with test, lint and typing tools
	uv sync

test: ## Run the unit tests (offline: no model calls, no API key needed)
	uv run pytest tests/unit_tests

integration_tests: ## Run the live tests (skipped unless the model's API key is set)
	uv run pytest tests/integration_tests -v

lint: ## Check the code with ruff
	uv run ruff check src tests

format: ## Fix what ruff can fix on its own (imports, simple rewrites)
	uv run ruff check --fix src tests

type: ## Type-check src with pyright
	uv run pyright

check: lint type test ## Run lint, type check and unit tests, as CI does
