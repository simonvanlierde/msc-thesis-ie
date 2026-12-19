# Profile sensitivity runs and full-stock memory

*Measurement report, November–December 2026. Timings describe the code and hosts at that time; rerun the commands before relying on them.*

Run these commands from the repository root with the locked dependencies.
The diagnostic results below record the Python version used for each measurement.
The profiler runs the production sensitivity drivers without plotting or retaining scientific outputs.
It uses SQ parameters and the committed 2022 weather backup, with no KNMI request.

Keep profiles, reports and generated packages under ignored `results/`.
The source GeoPackage contains energy labels whose redistribution permission is unresolved.
The packaging command creates a private copy of the open-input subset; it does not publish it.

## Reproduce a measurement

On Linux with a user systemd session, cap each run at 8 GiB with no swap.
Set the three thread variables before importing NumPy.
Use a fresh output name for every run: existing profiles and release folders are refused.

```sh
mkdir -p results/profiling
systemd-run --user --scope -p MemoryMax=8G -p MemorySwapMax=0 \
  timeout 600 env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  PYTHONHASHSEED=0 PYTHONFAULTHANDLER=1 \
  uv run --locked --group dataset python -m scripts.profile_sensitivity \
  --source results/geodata/BAG_buildings_with_residence_data_full.gpkg \
  --profile results/profiling/threshold-200.prof \
  sensitivity --sample 200 --steps 3 > results/profiling/threshold-200.json
```

Omit `--sample 200` to run every building selected by `read_buildings`.
`--variable` takes any of the 16 analyses in `SA_SPECS` (`cdm/sensitivity_analysis.py`) and uses its sweep range.
`SEER` calculates cooling demand once, then varies impacts; the default `T_thresh_C` recalculates it at each step.
`--weather-years N` uses the N years ending 2022 (up to 5). Sweeps use three points by default. A seed of 42 fixes the sample.

To measure full release packaging, replace the final command arguments with:

```sh
uv run --locked --group dataset python -m scripts.profile_sensitivity \
  --source results/geodata/BAG_buildings_with_residence_data_full.gpkg \
  --profile results/profiling/package-full.prof \
  package --output results/profiling/dataset-full > results/profiling/package-full.json
```

Apply the same systemd, timeout and environment prefix to that command.
Packaging reads every source row before excluding invalid geometries.
For a small packaging control, save the committed 2,000-row fixture under layer `BAG_buildings_full`:

```sh
uv run --locked python - <<'PY'
import geopandas as gpd
stock = gpd.read_file("tests/fixtures/bag_2000.gpkg", layer="buildings")
stock.to_file("results/profiling/source-2000.gpkg", layer="BAG_buildings_full", driver="GPKG")
PY
```

Read CPU costs from the profile:

```sh
uv run --locked python - <<'PY'
import pstats
pstats.Stats("results/profiling/threshold-200.prof").strip_dirs().sort_stats("cumulative").print_stats(20)
PY
```

Each successful run prints one JSON object with elapsed seconds, peak resident memory in MiB,
workload size, Python and dependency versions, JIT state, thread settings, and source/lock checksums.
The timer includes input reads and profiling overhead but excludes imports and provenance checksums.
Peak memory covers the entire fresh process, including imports and checksums.
Progress bars are disabled so their background thread does not distort the call profile.
Exit codes are 0 for success, 1 for invalid scientific inputs, 2 for command usage, and 3 for execution failures.

## Diagnostic result

The full source has 245,655 rows. The production filter selects 64,393 labelled, in-use residential
and office buildings. These counts describe different workloads; full-stock cooling demand uses
all 64,393 eligible buildings, while packaging reads all 245,655 source rows.

The first diagnostic runs on a shared Linux development machine used CPython 3.14.4 with JIT off,
NumPy 2.5.3, pandas 3.0.6, GeoPandas 1.1.4 and Shapely 2.1.2. The CPU was an AMD Ryzen 7 H 255.
Each BLAS/OpenMP limit was one thread. Processes were fresh and the filesystem cache was warm.
Processes were not pinned to CPUs. Each path was measured in three fresh processes.
The table gives the median, observed range and highest peak memory. These observations locate costs;
they are not a before/after benchmark or a promise of run time.

| Path | Workload | Median seconds (range) | Peak memory |
| --- | --- | --- | --- |
| Threshold SA | 200 buildings, 8,760 hours, 3 steps | 1.25 (1.20–1.32) | 325 MiB |
| Threshold SA | 64,393 buildings, 8,760 hours, 3 steps | 29.7 (29.5–34.8) | 538 MiB |
| SEER SA | 200 buildings, 8,760 hours, 3 steps | 1.19 (1.09–1.28) | 306 MiB |
| SEER SA | 64,393 buildings, 8,760 hours, 3 steps | 9.00 (8.71–12.1) | 426 MiB |
| Package | 2,000 source rows | 0.280 (0.254–0.321) | 214 MiB |
| Package | 245,655 source rows; 245,508 valid rows | 15.0 (14.1–15.8) | 941 MiB |

The first full threshold profile spent 27.6 of 29.7 seconds in cooling-demand metrics.
NumPy percentile partitioning accounted for 5.88 seconds within that stage.
The full SEER profile called the demand stage once, as intended; its three impact steps cost about 0.3 seconds together.
Packaging spent 6.16 seconds in ZIP compression and 2.58 seconds writing CSV.
The existing thermal chunks kept measured peak memory below 1 GiB in both full-stock paths.
These profiles do not identify an urgent memory fix.

The experiment covers two driver families for one weather year. It does not reproduce every
variable, the production multi-year weather window, hourly-result retention, or the historical 20-hour job.
[sensitivity-workload.md](sensitivity-workload.md) profiles the full 15-analysis workload and the 5-year window.
Measure on a quiet host before choosing process counts or a new sensitivity method.
Use the existing CodSpeed benchmarks for regression detection; shared-machine timings cannot establish a speedup.

## Thread cap and partitioned percentile cap

Two changes cut CPU time. On the committed fixture every result stays bitwise equal. Elsewhere
the peaks stay bitwise equal, and the capped energy can differ by about 4e-16 relative, because
the kept and capped hours are summed apart. Both were measured on a shared
12-core host with a load average of 90-112, so the table gives process CPU time, not wall time.
Each row uses the 2,000-building fixture with synthetic labels and the five backup weather years
(2018-2022), as `tests/test_percentile_sweep.py` builds it.

| Change | Workload | Before (CPU s) | After (CPU s) |
| --- | --- | --- | --- |
| BLAS threads 4 -> 1 in `thermodynamic_model` | Demand stage, 4 chunk threads, pinned to 4 CPUs, 5 runs each | median 4.15 (3.71-4.39) | median 1.94 (1.27-2.40) |
| Same | Same, not pinned, 3 runs each | median 4.26 (3.66-7.01) | median 1.33 (1.33-3.21) |
| Partitioned cap | `calc_cooling_demand_percentile`, 400 buildings x 43,800 h, 1 thread, median of 7, 2 processes | 0.096 / 0.102 | 0.067 / 0.068 |

Snakemake exports `OPENBLAS_NUM_THREADS={threads}` to each shell job. The demand stage already
runs `{threads}` chunk threads, and each calls OpenBLAS, so the rule now sets one BLAS thread,
like the sensitivity rules. The scalar cap now partitions each year once in place, sums the hours
up to the percentile's lower rank, and adds the cap for every later hour. The old path also
allocated a capped copy of the whole block. The 12 cooling columns of the demand stage hashed the
same before and after both changes. Run-to-run spread on this host is wide. The CodSpeed benchmarks cover the partitioned cap, since
they run in-process; the BLAS cap needs the rule's Snakemake benchmark file from a quiet host.

## Heat balance as one matrix product

The net hourly heat is linear in a few coefficients per building. The scalar path builds them
(n × k) and an hourly basis (k × hours) in float64, then multiplies the two once in float32. The
basis rows are the air temperature difference, the UHI fraction, a constant, the 8 solar
directions, and per end use the people profile times the temperature difference and times the UHI
fraction, plus the three presence profiles. With two end uses, k is 21. A NumPy float64 value of a
parameter that promoted the old transmission, infiltration or UHI term (the threshold and UHI scale
sweeps, and Morris) makes the product float64, as it made the flow-by-flow sum. The
internal-gain parameters never promoted, so the lighting sweep stays float32. The flow-by-flow path
(`_calculate_heat_flows`) stays for hourly outputs.

Results are not bitwise equal. Against a float64 run of the flow-by-flow path, on the 1,978-building
fixture and the 2,000-building synthetic stock, with the five 2018-2022 backup weather years:

| Path | Max per-building relative difference | Max stock-sum relative difference |
| --- | --- | --- |
| Flow-by-flow, float32 (before) | 5.8e-6 | 1.5e-8 |
| Matrix product, float32 (after) | 2.9e-6 | 5.8e-9 |
| After against before | 6.7e-6 | 1.5e-8 |

The worst cases are the capped metrics; the uncapped energy moves by at most 4.6e-7. The lighting
sweep (3 points, fixture) is within 7.4e-6 per building and 7.7e-9 on stock sums of float64, against
1.4e-5 and 2.0e-8 for the old float32 path. The product is
closer to float64 because the coefficients are rounded once, not the building inputs before each flow.

The table below gives process CPU time (user plus system) and peak RSS, median of 3 fresh processes,
interleaved before and after, on the fixture with the 2021-2025 KNMI series (43,800 hours), SQ
parameters and one BLAS thread. The one-minute load average was 126-195 on 12 cores.

| Step | Before | After |
| --- | --- | --- |
| One chunk (91 buildings × 43,800 h, 1 thread, median of 7) | 0.049 CPU-s | 0.027 CPU-s |
| `run_cdm_stage.py cooling-demand`, 4 chunk threads | 2.29 CPU-s, 531 MiB | 1.62 CPU-s, 306 MiB |
| `run_cdm_stage.py lca` | 0.79 CPU-s, 152 MiB | 0.94 CPU-s, 171 MiB |
| Intermediate file | 1.7 MB GeoPackage | 0.6 MB GeoParquet |
| `run_morris_sensitivity.py`, 16 trajectories (42 unique thermal points) | 91.1 CPU-s, 997 MiB | 35.1 CPU-s, 444 MiB |

The stage rows include imports and file input and output. On the fixture the GeoParquet read in
`lca` costs more than it saves, mostly the pyarrow import; on the full stock the earlier profile
measured 1.51 to 0.48 CPU-s for the read and 2.18 to 0.50 CPU-s for the write. The Morris screen
now prepares building parameters and time series once per solar shading value and runs the thermal
points that share it as one sweep, which also removes the per-point internal-gain work. The Morris
row was measured before `solar_shading_factor` joined the screen. The published GeoPackage and CSV
are identical to those from a GeoPackage intermediate (`assert_frame_equal`, `check_exact=True`).
