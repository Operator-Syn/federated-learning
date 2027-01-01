# Repository entry points. Run `make` (or `make help`) from the repository root.
#
# The specification keeps its own Makefile in docs/spec/ — it carries the LaTeX rules and
# knows its sources. This file only collects the tasks you actually run day to day, so the
# commands are discoverable without reading docs.
#
# Nothing here writes tracked files: the spec's PDF and LaTeX auxiliaries are ignored by
# docs/spec/.gitignore, and experiment output belongs in runs/ (ignored as well).

UV ?= uv
SPEC_DIR := docs/spec
# What ruff formats: Python files. Notebooks are left out, because rewriting one disturbs an open kernel.
FORMATTED := src scripts tests .agents

.DEFAULT_GOAL := help
.PHONY: help sync spec spec-check spec-audit selftest lint typecheck test format notebooks eda literature literature-check literature-figure literature-provenance literature-trace literature-library-search literature-match map-check check clean

help: ## Show this help
	@awk 'BEGIN {FS = ":.*## "; printf "\nUsage: make <target>\n\n"} \
	      /^[a-zA-Z_-]+:.*?## / { printf "  %-12s %s\n", $$1, $$2 }' $(MAKEFILE_LIST)
	@printf "\n"

sync: ## Create/refresh the environment from uv.lock
	$(UV) sync --extra dev

spec: ## Build the technical specification PDF (docs/spec/technical-spec.pdf)
	$(MAKE) -C $(SPEC_DIR)

spec-check: ## Check that the specification's names match the implementation
	$(UV) run python scripts/check_glossary.py

spec-audit: ## Build the spec PDF and audit the artifact (notation, headings, standalone, margins)
	@if command -v latexmk >/dev/null 2>&1; then \
	  $(UV) run python scripts/check_spec.py; \
	else \
	  printf 'skipping spec audit: latexmk is not installed (see docs/spec/README.md)\n'; \
	fi

selftest: ## Fail if a gate has stopped rejecting what it exists to reject
	$(UV) run python scripts/selftest_gates.py

lint: ## Ruff: rules and formatting (rules in pyproject.toml; `make format` repairs the formatting)
	$(UV) run ruff check .
	$(UV) run ruff format --check $(FORMATTED)

typecheck: ## Type-check src, scripts and tests with basedpyright (scope set in pyproject.toml)
	$(UV) run basedpyright

test: ## Run the pytest suite (made-up data, no partner data)
	$(UV) run pytest -q

format: ## Apply ruff formatting to Python sources
	$(UV) run ruff format $(FORMATTED)

notebooks: ## Fail if a notebook would be committed with outputs (judges the stored form)
	$(UV) run python scripts/check_notebook_outputs.py --stored-form

eda: ## Run the EDA notebook and replace its one PDF in runs/eda-snapshots/ (ignored)
	$(UV) run python scripts/export_eda_snapshot.py

literature: ## Run the literature searches and rebuild the method logs (needs network)
	$(UV) run python scripts/literature_search.py
	$(UV) run python scripts/literature_search.py --link
	$(UV) run python scripts/literature_screening.py
	$(UV) run python scripts/openalex_match.py
	$(UV) run python scripts/build_literature_figure.py
	$(UV) run python scripts/build_literature_diagram.py

literature-check: ## Fail if the literature method logs disagree with the stored searches
	$(UV) run python scripts/check_literature_method.py

literature-provenance: ## Record where each held PDF came from (reads every PDF)
	$(UV) run python scripts/library_provenance.py

literature-library-search: ## Run the ten library strings and rebuild their logs (needs network)
	$(UV) run python scripts/library_search.py

literature-trace: ## Record a locator for every held PDF (calls OpenAlex)
	$(UV) run python scripts/library_trace.py

literature-figure: ## Rebuild the flow figure and the process diagram from the method logs
	$(UV) run python scripts/build_literature_figure.py
	$(UV) run python scripts/build_literature_diagram.py

literature-match: ## Check every included work against the DOI registries and OpenAlex (needs network)
	$(UV) run python scripts/openalex_match.py

map-check: ## Fail if a tracked file is missing from the onboarding skill's repository map
	$(UV) run python -B .agents/skills/onboarding/scripts/check_repository_map.py

check: lint typecheck test selftest spec-check spec-audit notebooks literature-check map-check ## Everything that must pass before a commit
	@printf "\nAll checks passed.\n"

clean: ## Remove build artifacts (spec PDF, LaTeX auxiliaries, caches)
	$(MAKE) -C $(SPEC_DIR) clean
	rm -rf .ruff_cache .pytest_cache
	find . -type d -name '__pycache__' -not -path './.venv/*' -prune -exec rm -rf {} +
