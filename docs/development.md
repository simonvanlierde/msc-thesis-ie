# Development

Python 3.15 is required. Install with `uv sync --locked`.
Run `pnpm -C dashboard install --frozen-lockfile` for the dashboard.
`just check` runs the Python and dashboard checks and the Snakemake dry run. It skips CI's licence checks (`just licenses`).
`just smoke` runs the model on the committed 2,000-building fixture, offline and without an EP-Online key.

The locked `immutables` dependency builds from source on Python 3.15.
Local installation needs a C compiler and C library headers.
The Dockerfile installs these build dependencies and removes them after installation.

| Path | Description |
| --- | --- |
| `cdm/` | The model package. Each module's docstring says what it covers. |
| `main.ipynb` | End-to-end notebook: cooling demand, environmental impacts, sensitivity analysis, result figures. |
| `gis.ipynb` | Preparation of the BAG geospatial data and spatial visualisations. |
| `Snakefile`, `workflow/`, `config/`, `profiles/` | The pipeline, the multi-city workflow, the city and weather settings, and the Slurm profile ([pipeline.md](pipeline.md), [cities.md](cities.md)). |
| `sources.toml` | The pinned file downloads, with their licences ([methods.md](methods.md#inputs)). |
| `data/input/parameters/` | All model input parameters, organised per scenario. Sources: [methods.md](methods.md#parameter-tables-and-their-sources). |
| `data/raw/` | Fetched inputs, ignored by Git. `data/fetches.jsonl` logs each fetch. |
| `data/output/` | The 2024 thesis results (before the urban heat island correction), per building type and energy label. They pin `scripts/paper_numbers.py`; they are not the current model output. |
| `dashboard/` | The interactive web dashboard ([its README](../dashboard/README.md)). |
| `scripts/` | Data acquisition and pipeline entry points. |
| `docs/` | The guides, the [decision records](decisions/hamilton-pilot.md), the [measurement reports](reports/performance.md), the pipeline DAG, and the headline figure. |
| `tests/` | Unit tests for the model, plus integration, multi-city, notebook-path, dashboard-figure, dataset and docs tests. |
| `benchmarks/` | CodSpeed performance benchmarks of the pipeline stages. |

## Checks

```bash
just check                     # lint, format check, types, Snakemake dry run, tests, dashboard
just --list                    # every recipe, including fmt, smoke and licenses
uv run prek install            # git hooks
```

CI and `just check` install the optional `dataset` group so the release allowlist and archive tests run too.
To run those checks locally, use `uv run --group dataset pytest tests/test_dataset_release.py`.
The committed building fixture uses real building inputs with synthetic energy labels;
[the fixture notes](../tests/fixtures/README.md) describe its source and limits.

CI runs the same checks on Python 3.15 for every pull request
([workflow](../.github/workflows/ci.yml)). On
commit, the hooks run ruff (lint and format), the dashboard formatter and `ty`. On push, they run
the test suite and the dashboard checks. Type errors fail both the hook and CI.
The [checks workflow](../.github/workflows/checks.yml) runs the other hooks (typos, rumdl, zizmor,
the YAML and TOML checks, `citesync check`) on every pull request, so a commit made without them still gets checked.
The [docker workflow](../.github/workflows/docker.yml) builds the pipeline image and runs `snakemake --version` in it when a pull request touches the Dockerfile, `pyproject.toml` or `uv.lock`, and weekly.
CI measures branch coverage and fails below 50% total coverage.
The integration test that uses the full Hague GeoPackage skips in CI because that file is local.
Unexpected warnings fail tests. The one documented exception covers a deprecated operator in Rasterio 1.5.

The dashboard's [Content Security Policy](../dashboard/index.html) uses `style-src 'unsafe-inline'`.
This permits inline CSS, including chart styles and any injected inline styles.
The `script-src 'self'` directive blocks inline scripts.

## Sampling profiles

Python 3.15 includes a [sampling profiler](https://docs.python.org/3.15/library/profiling.sampling.html).
Create the output directory before you run it:

```bash
mkdir -p results
```

Sample the model-stage benchmarks:

```bash
uv run python -m profiling.sampling run --flamegraph -o results/profile.html -m pytest benchmarks/ -q
```

Replace the benchmark invocation with the workload to measure. Keep profiles under the ignored `results/` directory.
The runtime upgrade alone does not establish a speed improvement for this model.

## Benchmarks

`benchmarks/` holds [pytest-codspeed](https://codspeed.io/docs/reference/pytest-codspeed) benchmarks
for the pipeline stages: parameter assignment, time series, heat balance, impacts and aggregation.
They run the real SQ parameters and one year of the committed backup weather on a 200-building
synthetic stock, so they need no Zenodo data. Without `--codspeed` they run once each as ordinary tests.

```bash
uv run pytest benchmarks/                                                     # run as tests
codspeed run --mode simulation -- uv run pytest benchmarks/ --codspeed        # measure locally
```

The [CodSpeed workflow](../.github/workflows/codspeed.yml) measures them with CPU simulation on every
push to `main` and every pull request that touches the Python code or its inputs, and reports
performance changes on the PR.

For real-stock sensitivity profiles and peak-memory measurements, use the commands in the
measurement reports [performance.md](reports/performance.md) and
[sensitivity-workload.md](reports/sensitivity-workload.md). These complement the synthetic CI benchmarks.

## Regenerating the figures

```bash
uv run python -m scripts.make_overview_figure

# Reproduces the committed SVG (no Graphviz binary required)
uv run snakemake --dag | uv run python scripts/dot_to_simple_svg.py > docs/pipeline_dag.svg
```

## Releasing

1. Set the version and date in `pyproject.toml` and `CITATION.cff`, run `uvx citesync@0.8.0 write` to copy them into `codemeta.json` and `.zenodo.json`, and date the CHANGELOG section (`## [X.Y.Z] - YYYY-MM-DD`). Merge that by PR.
2. Tag the merged commit and push the tag: `git tag vX.Y.Z <sha> && git push origin vX.Y.Z`. The `release` workflow makes a draft GitHub release. Its notes are the CHANGELOG section for that version, and it attaches a CycloneDX SBOM for the pipeline and for the dashboard, each with a signed build-provenance bundle (`*.intoto.jsonl`). A tag fails before any draft is made when it is not on `main`, when `pyproject.toml`, `CITATION.cff` or `.zenodo.json` give another version, or when its CHANGELOG section is missing or empty: fix that, delete the tag (`git tag -d vX.Y.Z && git push origin :refs/tags/vX.Y.Z`) and tag again.
3. Read the draft, edit its notes if you want a summary on top, and publish it. Publishing is the release: Zenodo archives it from `.zenodo.json` and mints a version DOI.
4. Put that DOI in `CITATION.cff` (`doi` and the "This version" identifier) and run `uvx citesync@0.8.0 write`: `citesync.toml` has it fill `codemeta.json`'s `identifier`. `citesync check` (also a prek hook) confirms they agree. The all-versions DOI, 10.5281/zenodo.24728675, stays the same.

To check an SBOM's provenance: `gh attestation verify <file>.cdx.json --repo simonvanlierde/msc-thesis-ie`.
