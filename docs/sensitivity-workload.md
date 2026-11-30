# Where the sensitivity run spends its time

This page profiles the curated sensitivity run (`scripts/run_sensitivity.py`, Snakemake rule
`sensitivity`) on the full stock, to decide how to parallelise it.
It extends [performance.md](performance.md), which profiled two of the 15 sweeps for one weather year.

The 20 h 23 min in issue #71 is not reproduced here.
I could not find the log, commit or machine behind it, so nothing below validates that figure.

## The workload

`SA_SPECS` in `scripts/run_sensitivity.py` lists 15 analyses, each swept over `sa_steps` = 21 values
on the full stock (64,393 eligible buildings), the status-quo scenario and the 2021–2025 weather window
(43,800 hours). One step is one call of the cooling-demand stage (building parameters, hourly time
series, heat balance over building chunks) plus a cheap impact stage.

| Group | Analyses | Demand-stage calls | Why |
| --- | --- | --- | --- |
| Global parameters that enter the demand | 6: `people_density_office`, `int_heat_gain_light_W_m2`, `T_thresh_C`, `uhi_scale`, `peak_cooling_percentile_cap`, `delta_T_summer_C` | 6 × 21 = 126 | The demand changes on every step. |
| Global parameters that enter only the impacts | 4: grid, production and end-of-life carbon intensity, refrigerant GWP | 4 × 21 = 84 | The sweep runs the full demand stage per step, but the demand does not change (see below). |
| Cooling-technology parameters | 4: `SEER`, leakage, material density, lifetime | 4 × 1 | The demand stage is hoisted out of the loop. |
| Total market penetration | 1 | 1 | Hoisted as well. |

Total: 215 demand-stage calls. Every hoisted analysis also makes 21 impact-stage calls.

PR #81 profiled `T_thresh_C` and `SEER` with three steps, one weather year (8,760 hours).
That covered one analysis from the first group and one from the third.
It did not cover the 5-year window, the four impact-only sweeps or the market-penetration sweep.
It also did not cover the post-processing.

## Method

- Driver: `scripts/profile_sensitivity.py sensitivity --variable <name>`, which now accepts all 15
  names, uses each analysis's own sweep range, and takes `--weather-years N` (the N years ending 2022).
  The committed backup covers 2018–2022, so `--weather-years 5` has the same 43,800 hours as the
  production window but different data.
- Stock: `BAG_buildings_with_residence_data_full.gpkg` from the private working tree, 64,393 buildings, no sampling.
- Each analysis ran in three fresh processes, one thread for BLAS and OpenMP, CPython 3.15.0 (JIT off),
  NumPy 2.5.3, pandas 3.0.6, Shapely 2.2.0, on a 12-core shared host.
  Ten global analyses ran 3 steps; the five hoisted ones ran all 21 steps.
  `--weather-years 5` ran for `T_thresh_C` only, 3 steps.
- The host load average (1 minute) ranged from 4 to 25 while these ran, so absolute seconds are inflated and noisy.
  Shares come from cProfile, which is robust to load, and a py-spy cross-check (100 Hz, `T_thresh_C`, 2 steps)
  agrees within about 5 points on the compute rows.
- Not run: the figure and summary post-processing on real output. I timed `post_process_SA_results`
  on synthetic 21-row results: 1.6–1.9 s per analysis, so about 27 s for all 15.

## Reproduce

One analysis, 5-year window, 21 steps, full stock (prefix and environment as in `docs/performance.md`):

```sh
uv run --locked --group dataset python -m scripts.profile_sensitivity \
  --source results/geodata/BAG_buildings_with_residence_data_full.gpkg \
  --profile results/profiling/threshold-5y.prof \
  sensitivity --steps 21 --weather-years 5 --variable T_thresh_C > results/profiling/threshold-5y.json
uv run python -m pstats results/profiling/threshold-5y.prof   # then: sort cumulative, stats 30
```

The JSON on stdout holds wall time, peak memory and the workload; the `.prof` file holds the call profile.
Both go under `results/profiling/`, which git ignores. Shares in the hot-path table are the
`cumulative` column divided by the total of the `.prof` file. Repeat per `--variable` and run three times.

The py-spy cross-check and the synthetic post-processing timing were one-off measurements.
No committed command reproduces them.

## Hot path

Share of total profiled time, median of three runs, for one `T_thresh_C` sweep over the 5-year window:

| Function | Cumulative | Self |
| --- | --- | --- |
| `run_cooling_demand_stage` | 99.3% | 0% |
| `calc_cooling_demand_percentile` (per chunk) | 30.3% | 6.4% |
| of which `ndarray.partition` (NumPy percentile) | 21.6% | 21.6% |
| `calc_cooling_demand_from_thermal_flows` | 27.2% | 24.1% |
| `calc_Q_ventilation` | 11.7% | 11.0% |
| `calc_Q_transmission` | 8.5% | 7.8% |
| `calc_Q_internal_heat` | 7.1% | 6.3% |
| `calc_Q_solar_radiation`, `calc_delta_T_air`, `calc_Q_infiltration` | 9.9% together | 8.6% |
| `run_impact_stage` | 0.1% | 0% |
| `read_buildings`, `add_parameters_to_buildings`, `create_time_series`, weather | 0.9% together | 0% |

The 1-year profile has the same order (demand stage 95.8%, percentile 29.1%).
The hoisted analyses (`market_penetration`, 21 steps) spend 76.6% in the one demand call and 10.3% in
21 impact calls; the rest is reading the stock. The impact stage costs 0.05–0.09 s per call.

Cost per demand-stage call, median of three runs (range in brackets), under the load above:

| Window | Seconds per call |
| --- | --- |
| 1 year (8,760 h), all 15 analyses | 9.4 (run medians 7.5–13.0) |
| 5 years (43,800 h), `T_thresh_C` | 67.8 (57.1–70.1) |

So the time goes into the per-chunk hourly heat balance and the percentile that caps peak demand.
The impact stage, I/O and parameter assignment are noise. Memory peaks at 0.57 GiB for the 5-year case.
`uhi_scale` runs about 30% slower per call than the other global sweeps; I did not look into why.

## Extrapolation

Single process, current code, full stock, 5-year window, 21 steps:

| Part | Calls | Seconds each | Total |
| --- | --- | --- | --- |
| Demand stage | 215 | 67.8 (57.1–70.1) | 4.0 h (3.4–4.2 h) |
| Impact stage | 315 | 0.06 | 19 s |
| Post-processing | 15 | 1.8 | 27 s |

Estimate: about 4 h, with a plausible range of 3 to 5 h.
The 1-year window gives about 34 min (215 × 9.4 s).

Assumptions:

1. Per-call cost does not depend on the swept value. Ten global sweeps agree within about 30%.
2. The 5-year cost per call, measured on one analysis, holds for the other nine global ones.
3. The idle host is not faster than these loaded timings by more than the stated range; I could not test this.
4. The code is as of `main` before the thread pool in PR #90.

Confidence: high for the ranking of the hot spots, medium for the 4 h figure.
It is about five times shorter than 20 h 23 min.
The old pre-hoist loop (315 calls) would give about 6 h on the same basis.
The gap is therefore not explained by the hoist.
Possible causes I could not check: a different machine, a pre-vectorisation code version
(`ec57573`, July 2026), more hours or buildings than the production filter selects, or a run that included
more than the 15 analyses. The "about 20 hours" line in `pipeline.md` was added in October, after those changes.
Get the original run log or commit before quoting any speedup against it.

## Wasted work

The four impact-only sweeps recompute an unchanged demand stage 84 times.
Their variables are read only in `cdm/environmental.py`, so they can use the hoisted path of the cooling-technology sweeps.
That removes 84 of 215 calls (39%), roughly 1.6 h of the 4 h, without parallelising anything.
I did not change the code in this step.

## Recommended parallelisation unit

Parallelise per step: one task is one (analysis, step) demand-stage call.

- 215 tasks of about one minute (5-year) beat 15 per-analysis tasks. Five analyses have one heavy
  call and ten have 21, so per-analysis scheduling leaves cores idle and its wall time is bounded by
  21 serial calls (about 24 min at 68 s each) however many cores there are.
- Tasks are independent and return five numbers, so assembling the result tables and the elasticities
  stays serial and unchanged.
- Each task needs the stock (about 0.57 GiB resident, 1–3 s to read), so one process per task slot is cheap.
- Per-building chunks are already parallel inside a task: PR #90 runs the chunks of the demand stage
  on a thread pool, 82 s at one worker, 32 s at four and 28 s at twelve for one 2030 scenario under load.
  That flat curve suggests memory bandwidth, not core count, is the limit. Stacking 12 processes
  on top of 12 threads each will not give 12 times more.
- Decide the split by measurement, not by core count: time a fixed batch of 24 tasks with 1, 2, 4, 6 and 12
  processes at one chunk thread each, then at two or four threads, and pick the best throughput.
  Run this on a quiet host and record the load.
- After hoisting the four impact-only sweeps, the task list is 131 demand calls plus the cheap impact sweeps.
  Measure the speedup against this page's baseline of the same code, not against 20 h 23 min.
