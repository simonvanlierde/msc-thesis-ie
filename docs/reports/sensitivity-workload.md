# Where the sensitivity run spends its time

*Measurement report, November–December 2026. Timings describe the code and hosts at that time; rerun the commands before relying on them.*

This page profiles the curated sensitivity run (`scripts/run_sensitivity.py`, Snakemake rule
`sensitivity`) on the full stock, to decide how to parallelise it.
It extends [performance.md](performance.md), which profiled two of the 15 sweeps for one weather year.

The 20 h 23 min in issue #71 is not reproduced here.
I could not find the log, commit or machine behind it, so nothing below validates that figure.

## The workload

`SA_SPECS` in `scripts/run_sensitivity.py` lists 16 analyses (15 when the timings below were taken),
each swept over `sa_steps` = 21 values on the full stock (64,393 eligible buildings), the status-quo scenario and the 2021–2025 weather window
(43,800 hours). Each point evaluates environmental impacts. The sweeps share the heat balance
where their inputs allow it.

| Sweeps | Stock-wide demand evaluations | Work reused across points |
| --- | ---: | --- |
| Cooling threshold, urban heat island, summer temperature, lighting | 4 × 21 | Building parameters and time series; each point is one heat-balance product per chunk |
| Office density | About 1.2 | Non-office demand across 21 points |
| Peak cooling percentile cap | 1 | Hourly demand and sorted building-years across 20 distinct caps |
| Four global impact factors, four technology parameters, and market penetration | 1 | Entire demand stage |

These evaluations previously numbered 135 after PR #93 and 215 before it.

PR #81 profiled `T_thresh_C` and `SEER` with three steps, one weather year (8,760 hours).
That covered the cooling-threshold sweep and one technology parameter.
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

One analysis, 5-year window, 21 steps, full stock (prefix and environment as in `docs/reports/performance.md`):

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

Historical estimate for a single process before PR #93 (215 demand-stage calls), full stock, 5-year window and 21 steps.
The current code makes about 87 stock-wide demand evaluations. The runs under [Full-stock timings](#full-stock-timings) were measured at 107, before the office-density change.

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
more than the 15 analyses. The "about 20 hours" line `pipeline.md` used to carry was added in October, after those changes.
Get the original run log or commit before quoting any speedup against it.

## Wasted work

The four impact-only sweeps recomputed an unchanged demand stage 84 times.
Their variables are read only in `cdm/environmental.py`, so PR #93 moved them to the hoisted path of the cooling-technology sweeps.
That removes 80 of 215 calls (37%), roughly 1.5 h of the 4 h estimate. The saving is counted, not timed.

### Peak-percentile sweep

The sweep computes one heat balance per chunk and sorts each building-year once. It uses
linear percentile interpolation and sums the extra range between successive caps.
The output has one row per whole cap; repeated caps are dropped.

One run per version used the archived 64,393 buildings, 2018–2022 backup weather, Python 3.15.0,
and four chunk threads pinned to the same physical cores. The 21 output rows matched exactly.

| Peak-percentile implementation | Wall time | CPU time | Peak RSS |
| --- | ---: | ---: | ---: |
| Recompute demand for each point | 314 s | 1,142 s | 1,031 MiB |
| Reuse hourly demand and partition for each cap | 62.2 s | 238 s | 753 MiB |
| Sort once and sum ranges across caps | 24.3 s | 77.1 s | 687 MiB |

### Weather sweeps and scalar memory

These runs used the same five years of backup weather and four chunk threads.
Each weather pair used one run per version. All output rows matched exactly.

| Sweep | Buildings | Points | Previous wall time | Current wall time |
| --- | ---: | ---: | ---: | ---: |
| Cooling threshold | 64,393 | 3 | 88.5 s | 79.1 s |
| Cooling threshold | 2,504 | 21 | 26.7 s | 20.8 s |
| Urban heat island scale | 2,504 | 21 | 32.2 s | 26.2 s |
| Summer temperature shift | 2,504 | 21 | 20.6 s | 15.8 s |

The scalar demand stage now adds each flow as soon as it is computed. On the same
2,504-building sample, median peak RSS fell from 762 MiB to 612 MiB across three
runs per version. The scalar metric vectors matched exactly.

### Office density sweep

Office people density changes only the population of the 638 office buildings.
The sweep computes the other 63,755 buildings once and the offices once per point.

Four runs alternated between versions on the archived 64,393 buildings, with
2018–2022 backup weather, 21 points, four chunk threads and one BLAS thread. All
21 summary rows matched exactly in every pairing. Unrounded per-building demand
also matched exactly at the first and last points.

| Run, in order | Wall time | Peak sampled RSS | One-minute host load, start to end |
| --- | ---: | ---: | ---: |
| Recompute every building, 1 | 815 s | 720 MiB | 23.9 to 36.3 |
| Offices only, 1 | 53.9 s | 762 MiB | 36.3 to 29.8 |
| Recompute every building, 2 | 417 s | 692 MiB | 29.8 to 18.4 |
| Offices only, 2 | 21.3 s | 726 MiB | 18.4 to 15.9 |

Wall time is the profiler's figure, which excludes imports. The host was heavily
loaded, so treat the speedup of 15 to 20 times as a range. The test suite ran
during the first recompute run. Peak RSS rose by 34 to 42 MiB because the stacked frame holds 21
copies of the office rows.

## Parallelism

The office density sweep computes the non-office buildings once
and the offices once per point in the same chunked pass.
Cooling threshold, urban heat island scale, summer temperature and lighting use chunk threads.
They prepare building parameters and time series once. Each point rebuilds only the air temperature
difference and runs the heat balance, one matrix product per chunk (see
[performance](performance.md#heat-balance-as-one-matrix-product)). The Morris screen runs its unique
thermal points the same way.
The peak-percentile sweep runs all caps against the same hourly demand. The nine impact-only
sweeps share one demand calculation and evaluate impacts serially.

The rule passes its allocated threads as the total `--workers` budget.
It limits native numerical libraries to one thread per chunk.

### Four-slot layout trial

Before the office and lighting reuse changes, the trial used 64,393 buildings from the September 2026 stock snapshot, with
43,800 hours from the 2018–2022 KNMI backup. Each layout evaluated the same four
points in each of the six demand-dependent global sweeps. It used Python 3.15.0
on a shared Ryzen 7 H 255 host with 12 online logical CPUs.

| Processes × chunk threads | Wall time | Peak sampled RSS | One-minute host load, start to end |
| --- | ---: | ---: | ---: |
| 1 × 4 | 8 min 1 s | 1.31 GiB | 10.8 to 12.5 |
| 2 × 2 | 7 min 56 s | 1.74 GiB | 12.5 to 13.6 |
| 4 × 1 | 7 min 41 s | 2.46 GiB | 13.6 to 12.6 |

Each row is one run. Peak RSS is the largest one-second snapshot of summed
process-tree RSS and can count shared pages more than once. The four-process
layout finished about 4% sooner and used about 1.9 times the memory of the
one-process layout. Given the variation in host load and the extra memory,
the trial favoured one process with four chunk threads.

### Full-stock timings

The full archived comparison used the same 64,393 buildings and weather as the
layout trial. It evaluated all 15 sweeps at 21 points each.

| Archived run | Wall time | Peak sampled RSS | One-minute host load, start to end |
| --- | ---: | ---: | ---: |
| One process, four chunk threads | 43 min 14 s | 1.33 GiB | 12.6 to 11.7 |
| Four processes, one chunk thread each | 41 min 55 s | 2.81 GiB | 11.7 to 1.70 |
| Morris, 16 trajectories | 17 min 57 s | 1.34 GiB | 1.70 to 4.69 |

All 15 sweep summaries agreed to a relative and absolute tolerance of
`1e-12`. The six demand-dependent sweep progress bars took 40 min 21 s in the
one-process run and 36 min 42 s in the four-process run. Time outside those
bars increased from 2 min 53 s to 5 min 13 s. This includes the other sweeps,
plotting and process setup. The comparison used one run per layout on a shared
host. Keep one process with four chunk threads as the default.

The live workflow used the rebuilt stock of 64,310 buildings and the 2021–2025
KNMI weather. The default sweep took 36 min 53 s and Morris took 18 min 3 s.
The runs produced 15 sweep summaries and 20 finite Morris index rows.

## Morris screening

`uv run snakemake --cores 4 sensitivity_morris` screens seven independently varied
inputs in the SQ scenario. It saves a CSV with the mean signed elementary effect
(`mu`), mean absolute effect (`mu_star`), standard deviation (`sigma`), and the
bootstrap confidence half-width for `mu_star` for each output and input pair.
Larger `mu_star` indicates a larger effect over the chosen range. A large
`sigma` can indicate nonlinearity or interactions. Interpret the indices as
screening for these bounds and this stock.

| Input | Range |
| --- | --- |
| Cooling threshold temperature | 23–26 °C |
| Urban heat island scale | 0.5–1.5 times the baseline ceiling |
| Summer temperature shift | 0–1.27 °C |
| Solar shading factor | 0.5–1.0 (SAP 2012 Table 6d, heavy to no overshading) |
| Ground temperature under the floor (`T_sub_C`, annual mean) | 10–16 °C (SQ 11.8 °C) |
| Seasonal swing of that ground temperature (`ground_temperature_amplitude_C`) | 0–5.1 K (constant ground to the KNMI 1 m soil amplitude) |
| Grid carbon intensity | 0.029–0.2622 kg CO₂e/kWh |

The default 16 trajectories and seed 42 are configurable via
`sa_morris_trajectories` and `sa_morris_seed`. Each trajectory varies one input at a
time from different joint starting points. The ranges define an illustrative
screening experiment. All other parameters are fixed at SQ values. The outputs
are cooling demand, peak cooling power, electricity use, greenhouse-gas
emissions and material demand, all per floor area.
