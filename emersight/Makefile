.DEFAULT_GOAL := help
UV ?= uv

.PHONY: help setup check lint typecheck test fmt clean

help: ## list targets
	@grep -E '^[a-zA-Z_-]+:.*## ' $(MAKEFILE_LIST) | awk -F ':.*## ' '{printf "  %-12s %s\n", $$1, $$2}'

setup: ## create the environment, install git hooks and the commit template
	$(UV) sync --all-extras
	$(UV) run pre-commit install --hook-type pre-commit --hook-type commit-msg
	git config --local commit.template .gitmessage

check: lint typecheck test ## everything CI runs

lint: ## ruff (lint + formatting)
	$(UV) run ruff check .
	$(UV) run ruff format --check .

typecheck: ## mypy (strict)
	$(UV) run mypy

test: ## pytest
	$(UV) run pytest

fmt: ## apply ruff formatting and safe fixes
	$(UV) run ruff format .
	$(UV) run ruff check --fix .

clean: ## remove build products and caches
	rm -rf .pytest_cache .mypy_cache .ruff_cache .coverage htmlcov dist build
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
