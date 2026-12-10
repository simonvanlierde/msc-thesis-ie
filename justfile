# List the recipes
default:
    @just --list

# Run CI's lint, format, type, dry-run and test steps and the dashboard check; skips CI's licence checks (`just licenses`)
check:
    uv run --locked ruff check .
    uv run --locked ruff format --check .
    uv run --locked ty check
    uv run --locked snakemake --dry-run --forceall --quiet
    uv run --locked --group dataset pytest
    pnpm -C dashboard check

# Run the status-quo (SQ) model on the committed 2,000-building fixture, offline and without an EP-Online key
smoke:
    uv run --locked pytest -s -q tests/test_integration.py::test_full_pipeline_sq_bag_with_synthetic_labels

# Type-check the model and scripts
types:
    uv run --locked ty check

# Fix lint findings and format the Python and dashboard code
fmt:
    uv run ruff check --fix .
    uv run ruff format .
    pnpm -C dashboard format

# Run the pre-commit hooks on all files
hooks:
    uv run prek run --all-files

# Check Python and dashboard dependency licences, as CI does
licenses:
    uv run --locked python scripts/check_dependency_licenses.py
    requirements=$(mktemp) && trap 'rm -f "$requirements"' EXIT && uv export --locked --no-default-groups --no-hashes --no-annotate --no-header --no-emit-project -q -o "$requirements" && uv run --locked --with licensecheck==2026.0.8 licensecheck -r "$requirements" --zero
    pnpm -C dashboard run licenses
