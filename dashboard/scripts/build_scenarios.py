#!/usr/bin/env python3
"""Convert the thesis CDM result CSVs into one compact JSON for the web dashboard.

Source of truth: ``results/CDM_results_{scenario}_full.csv`` — real thesis
model output, aggregated per building archetype (building_type x energy_class).
This step only reshapes and rolls up those numbers; it invents nothing.

Run:  python dashboard/scripts/build_scenarios.py
Out:  dashboard/public/data/scenarios.json
Check the committed JSON without the CSVs:  python dashboard/scripts/build_scenarios.py --check

No third-party deps (stdlib csv/json) so it runs anywhere without the model env.
"""

# CLI build script (not the linted scientific package): prints, asserts, deferred imports are intentional.
# ruff: noqa: D103, E741, EXE001, S101, T201
from __future__ import annotations

import csv
import json
import re
import tomllib
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SRC = REPO / "results"
OUT = REPO / "dashboard" / "public" / "data" / "scenarios.json"
PARAMETERS = REPO / "data" / "input" / "parameters"

# Scenario key -> human label. Order matters for the UI timeline.
SCENARIOS = {
    "SQ": "Status quo (present)",
    "2030": "2030",
    "2050_L": "2050 — low",
    "2050_M": "2050 — medium",
    "2050_H": "2050 — high",
}

# The four life-cycle GHG stages, in life-cycle order (production -> use -> EoL).
# refrigerant leaks are a use-phase direct emission, kept separate from grid use.
GHG_STAGES = {
    "production_phase": "Equipment production",
    "electricity": "Operational electricity",
    "refrigerant_leaks": "Refrigerant leakage",
    "EoL_phase": "End-of-life",
}

# Impact categories carried through to the LCA view. label + unit for the axis.
CATEGORIES = {
    "GHG_emissions_total_kgCO2eq": ("Climate change", "kg CO₂-eq"),
    "ADP_kgSbeq": ("Abiotic resource depletion", "kg Sb-eq"),
    "CSI_kgSieq": ("Crustal scarcity", "kg Si-eq"),
}


def _f(v: str) -> float:
    return float(v) if v not in ("", "nan") else 0.0


def classify(building_type: str) -> dict[str, str]:
    """Split the archetype name into the orthogonal facets the UI filters on."""
    bt = building_type.lower()
    return {
        "use": "Office" if "office" in bt else "Residential",
        "age": "New" if bt.startswith("new") else "Old",
        "form": "Highrise" if "highrise" in bt else "Lowrise",
    }


def read_scenario(key: str, src_dir: Path) -> list[dict]:
    path = src_dir / f"CDM_results_{key}_full.csv"
    rows: list[dict] = []
    with path.open() as fh:
        for r in csv.DictReader(fh):
            facets = classify(r["building_type"])
            rows.append(
                {
                    "building_type": r["building_type"],
                    "energy_class": r["energy_class"],
                    **facets,
                    "floor_area_m2": _f(r["floor_area_total_m2"]),
                    "E_cooling_kWh": _f(r["E_cooling_kWh"]),
                    "P_peak_kW": _f(r["P_cooling_peak_kW"]),
                    "electricity_kWh": _f(r["electricity_use_kWh"]),
                    "ghg": {
                        "production_phase": _f(r["GHG_emissions_production_phase_kgCO2eq"]),
                        "electricity": _f(r["GHG_emissions_electricity_kgCO2eq"]),
                        "refrigerant_leaks": _f(r["GHG_emissions_refrigerant_leaks_kgCO2eq"]),
                        "EoL_phase": _f(r["GHG_emissions_EoL_phase_kgCO2eq"]),
                    },
                    "GHG_emissions_total_kgCO2eq": _f(r["GHG_emissions_total_kgCO2eq"]),
                    "ADP_kgSbeq": _f(r["ADP_kgSbeq"]),
                    "CSI_kgSieq": _f(r["CSI_kgSieq"]),
                },
            )
    return rows


def summarise(rows: list[dict]) -> dict:
    def s(key: str) -> float:
        return sum(r[key] for r in rows)

    totals = {
        "floor_area_m2": s("floor_area_m2"),
        "E_cooling_kWh": s("E_cooling_kWh"),
        "electricity_kWh": s("electricity_kWh"),
        "GHG_emissions_total_kgCO2eq": s("GHG_emissions_total_kgCO2eq"),
        "ADP_kgSbeq": s("ADP_kgSbeq"),
        "CSI_kgSieq": s("CSI_kgSieq"),
    }
    lca_by_stage = {stage: sum(r["ghg"][stage] for r in rows) for stage in GHG_STAGES}
    return {"totals": totals, "lca_by_stage": lca_by_stage}


def build(src_dir: Path, paper_numbers: Path) -> dict:
    status_quo = json.loads(paper_numbers.read_text())["status_quo"]
    scenarios = {}
    for key, label in SCENARIOS.items():
        rows = read_scenario(key, src_dir)
        scenarios[key] = {"label": label, **summarise(rows), "archetypes": rows}
    return {
        "meta": {
            "source": "Cooling demand model run, results/CDM_results_*.csv",
            # The modelled share of home and office floor area (labelled, in-use pands); the totals are not scaled up.
            "coverage_floor_area_share": status_quo["coverage_floor_area_share"],
            # The city's highest hour of summed demand (SQ), which docs/methods.md states.
            "coincident_peak_kW": status_quo["coincident_peak_kW"],
            "ghg_stages": GHG_STAGES,
            "categories": {k: {"label": l, "unit": u} for k, (l, u) in CATEGORIES.items()},
            "scenario_order": list(SCENARIOS),
        },
        "scenarios": scenarios,
        "numbers_moved": numbers_moved(),
    }


# Files that type model figures into their text. page_figures recomputes every such figure from the
# data and the model parameters, so a text that no longer matches the data fails the check.
README = REPO / "README.md"
COMPONENTS = REPO / "dashboard" / "src" / "components"
HERO, HOW, FORK, LCA, CODA = (COMPONENTS / f"{n}.tsx" for n in ("TodayHero", "HowItWorks", "Fork", "LcaView", "Coda"))
META = REPO / "dashboard" / "src" / "lib" / "scenarioMeta.ts"
INDEX = REPO / "dashboard" / "index.html"  # social preview text, beside og.png
METHODS = REPO / "docs" / "methods.md"

# The v1.1.0 release's totals, the baseline docs/methods.md compares the current run against.
V110_E_COOLING_KWH = {
    "SQ": 527_244_949.13,
    "2030": 528_269_506.68,
    "2050_L": 492_181_467.30,
    "2050_M": 655_116_972.82,
    "2050_H": 944_529_798.78,
}
V110_SQ = {"electricity_kWh": 59_473_062.08, "GHG_emissions_total_kgCO2eq": 18_355_395.38, "ADP_kgSbeq": 28.436}

# "How the numbers moved": the 2024 thesis results, then each row of the methods page's table.
THESIS_RESULTS = REPO / "data" / "output"  # the committed 2024 thesis results
REPO_URL = "https://github.com/simonvanlierde/msc-thesis-ie"
METHODS_URL = f"{REPO_URL}/blob/main/docs/methods.md"
THESIS_URL = "https://repository.tudelft.nl/record/uuid:32222863-536f-464a-b8c6-6c2283a7249a"
MOVED_HEADING = "### How the numbers moved since v1.1.0"
# Table header -> (scenarios.json key, factor from the table's unit to the model's, decimals shown).
MOVED_COLUMNS = {
    "Floor area (million m²)": ("floor_area_m2", 1e6, 2),
    "Cooling demand (GWh)": ("E_cooling_kWh", 1e6, 1),
    "Electricity (GWh)": ("electricity_kWh", 1e6, 1),
    "GHG (kt CO₂-eq)": ("GHG_emissions_total_kgCO2eq", 1e6, 1),
    "ADP (kg Sb-eq)": ("ADP_kgSbeq", 1, 1),
}
# The dashboard's plain name for each step, keyed by the step as the methods table names it (without
# "+ " and the PR number). The table's first row, v1.1.0 as published, holds every change since the thesis.
# A new table row fails the build and --check until it has a name here.
STEP_LABELS = {
    "2024 thesis": "2024 thesis results",
    "v1.1.0 as published": "v1.1.0: local heat island, 2021\N{EN DASH}2025 weather, 2025 grid and buildings",
    "v1.1.0 code, new BAG and label data": "Building and energy-label data of December 2026",
    "BLAS thread cap, partitioned cap": "Thread limits for parallel runs",
    "presence schedule on the local clock": "Occupancy hours corrected for summer time",
    "one building per pand": "Each building counted once, not per roof part",
    "reporting fixes": "Reporting fixes",
    "ADP intensity, SQ office density": "Office occupancy corrected",
    "unused inputs removed": "Unused inputs removed",
    "float32 matrix heat balance": "Faster heat-balance arithmetic",
    "solar gain on vertical facades": "Sunlight on walls and windows by direction",
    "one EP-Online label per residence": "One energy label per home",
}

# From CSV columns scenarios.json does not carry: a build checks them against the SQ result CSV,
# --check only finds them in the text.
STOCK_LITERALS = {
    "residents": 467_832,  # MODELLED_RESIDENTS: residential population in the SQ stock
    "buildings_thousands": 63,  # "~63,000 buildings"
}


def _pct(x: float) -> int:
    """Round a share to a whole percent the way the page shows it (half up)."""
    return int(100 * x + 0.5)


def _signed(change: float) -> str:
    """A relative change as the README prints it: "+24%", or "-7%" with a U+2212 minus sign."""
    return f"{'+' if change >= 0 else '\N{MINUS SIGN}'}{_pct(abs(change))}%"


def _market_penetration(params_dir: Path) -> dict[str, float]:
    """SQ share of floor area with installed cooling, per building type (the model's total_MPR)."""
    with (params_dir / "parameters_building_type.csv").open() as fh:
        return {
            r["building_type"]: sum(float(v) for k, v in r.items() if k.startswith("cooling_technology_share"))
            for r in csv.DictReader(fh)
            if r["scenario"] == "SQ"
        }


# Where a phrase must appear: a whole file, or one scenario's block of a file (scenarioMeta.ts).
Place = Path | tuple[Path, str]


def page_figures(data: dict, params_dir: Path) -> list[tuple[Place, str]]:
    """Each (place, phrase) the README and the page must show, with the figure recomputed from the data."""
    scen = data["scenarios"]
    sq = scen["SQ"]
    rows, totals, stages = sq["archetypes"], sq["totals"], sq["lca_by_stage"]
    mpr = _market_penetration(params_dir)
    toml = tomllib.loads((params_dir / "parameters.toml").read_text())
    base, by_scen = toml["base"], toml["scenario"]
    with (params_dir / "parameters_cooling_technology.csv").open() as fh:
        seer = [float(r["SEER"]) for r in csv.DictReader(fh) if r["scenario"] == "SQ"]

    def change(key: str, metric: str) -> float:
        return scen[key]["totals"][metric] / totals[metric] - 1

    def grid(key: str) -> int:  # g CO2-eq per kWh, as the model applied it
        return round(1000 * scen[key]["lca_by_stage"]["electricity"] / scen[key]["totals"]["electricity_kWh"])

    def office_share(metric: str) -> int:
        return _pct(sum(r[metric] for r in rows if r["use"] == "Office") / totals[metric])

    def cooled_area(use: str) -> float:
        sub = [r for r in rows if r["use"] == use]
        return sum(r["floor_area_m2"] * mpr[r["building_type"]] for r in sub) / sum(r["floor_area_m2"] for r in sub)

    def warming(key: str) -> str:  # summer delta T to one decimal, half up, as scenarioMeta.ts shows it
        return f"{int(10 * by_scen[key]['delta_T_summer_C'] + 0.5) / 10:g}"

    def stock(key: str) -> str:
        p = by_scen[key]
        return f"{_signed(p['building_stock_growth_residential_new'])} new homes, {_signed(p['building_stock_growth_office_old'])} old offices"

    demand, ghg, paths = "E_cooling_kWh", "GHG_emissions_total_kgCO2eq", ("2050_L", "2050_M", "2050_H")
    unmet = sum(r[demand] * (1 - mpr[r["building_type"]]) for r in rows)
    unmet_pct, homes_uncooled = _pct(unmet / totals[demand]), _pct(1 - cooled_area("Residential"))
    ghg_tot = totals[ghg]
    depletion = [
        scen[k]["totals"][c] / totals[c] for k in paths for c in ("ADP_kgSbeq", "CSI_kgSieq")
    ]  # 2050 material depletion, as a multiple of today
    depletion_phrase = f"material-depletion impacts reach {min(depletion):.1f} to {max(depletion):.1f} times today's"
    fold = max(scen[k]["totals"][ghg] for k in paths) / min(scen[k]["totals"][ghg] for k in paths)
    grid_change = f"from {grid('SQ')} to {grid('2030')} g CO₂-eq/kWh"
    low = by_scen["2050_L"]
    buildings = f"~{STOCK_LITERALS['buildings_thousands']},000 buildings"
    years = f"{int(base['weather_data_start_year'])}\N{EN DASH}{int(base['weather_data_end_year'])}"
    comfort_sq = f"{by_scen['SQ']['T_thresh_C']:g} °C"

    coverage = _pct(data["meta"]["coverage_floor_area_share"])

    def since_v110(metric: str) -> int:
        return _pct(abs(totals[metric] / V110_SQ[metric] - 1))

    future = [scen[k]["totals"][demand] / V110_E_COOLING_KWH[k] - 1 for k in scen if k != "SQ"]

    return [
        # README.md, Key findings and How the model works
        (README, f"needs **{round(totals[demand] / 1e6)} GWh** of cooling"),
        (README, f"covers the **{coverage}%** of home and office floor area"),
        (README, f"Offices make up **{office_share('floor_area_m2')}%** of the floor area"),
        (README, f"account for **{office_share(demand)}%** of cooling demand"),
        (README, f"**{office_share(ghg)}%** of cooling emissions"),
        (README, f"About **{unmet_pct}%** of cooling demand goes unmet"),
        (README, f"(~{homes_uncooled}% in the model baseline)"),
        (README, f"**{_signed(change('2050_L', demand))}** (Low, combining {low['T_thresh_C']:g} °C adaptive"),
        (README, f"with {_pct(-low['building_stock_growth_office_old'])}% less old office floor area"),
        (
            README,
            f"**{_signed(change('2050_M', demand))}** (Medium), and **{_signed(change('2050_H', demand))}** (High)",
        ),
        (README, f"2050 Low (**{_signed(change('2050_L', ghg))}**) and Medium (**{_signed(change('2050_M', ghg))}**)"),
        (README, f"rise **{_signed(change('2050_H', ghg))}** in 2050 High"),
        (README, f"{years} weather with an air-temperature"),
        (README, f"Dutch electricity grid ({grid('SQ')} g CO₂-eq/kWh)"),
        (README, depletion_phrase),
        (README, buildings),
        # index.html, the link preview's description and the og.png alt text
        (
            INDEX,
            f"Offices make up {office_share('floor_area_m2')}% of The Hague's floor area but cause {office_share(ghg)}% of its",
        ),
        (
            INDEX,
            f"Offices make up {office_share('floor_area_m2')}% of the floor area but cause {office_share(ghg)}% of cooling",
        ),
        # methods.md, How the numbers moved since v1.1.0
        (METHODS, f"SQ cooling demand is {_pct(totals[demand] / V110_E_COOLING_KWH['SQ'] - 1)}% higher"),
        (
            METHODS,
            f"electricity {since_v110('electricity_kWh')}%, GHG {since_v110(ghg)}%, and ADP {since_v110('ADP_kgSbeq')}% lower",
        ),
        (METHODS, f"is {data['meta']['coincident_peak_kW'] / 1e3:,.0f} MW"),
        (METHODS, f"demand rises by {_pct(min(future))}\N{EN DASH}{_pct(max(future))}%"),
        # TodayHero.tsx
        (HERO, f"MODELLED_RESIDENTS = {STOCK_LITERALS['residents']};"),
        (HERO, f'value: "{unmet_pct}%"'),
        (HERO, f"{unmet_pct}% goes unmet"),
        (HERO, f"so {round(unmet / 1e6)} GWh"),
        (HERO, f"about {homes_uncooled}% of Hague homes"),
        (HERO, f"electricity ({_pct(stages['electricity'] / ghg_tot)}%)"),
        (HERO, f"refrigerant leaks ({_pct(stages['refrigerant_leaks'] / ghg_tot)}%)"),
        (HERO, f"the machines ({_pct((stages['production_phase'] + stages['EoL_phase']) / ghg_tot)}%)"),
        (HERO, f"({grid('SQ')} g CO₂-eq/kWh)"),
        (HERO, f"{years} KNMI weather"),
        (HERO, f"stay below {comfort_sq}"),
        # HowItWorks.tsx
        (HOW, buildings),
        (HOW, f"any heat above {comfort_sq}"),
        (HOW, f'fig: "{_pct(cooled_area("Residential"))}%"'),
        (HOW, f"vs {_pct(cooled_area('Office'))}% of offices"),
        (HOW, f"{min(seer):g}\N{EN DASH}{max(seer):g}"),
        (HOW, f'fig: "{len(seer)}", figCap: "active cooling technologies'),
        (HOW, f'fig: "{base["peak_cooling_percentile_cap"]:g}%"'),
        # Fork.tsx, LcaView.tsx, Coda.tsx (NearTerm.tsx shows the 2030 blurb from scenarioMeta.ts)
        (FORK, f"Cooling emissions vary {round(fold)}-fold"),
        (LCA, depletion_phrase),
        (CODA, f"comfort set at {by_scen['2050_L']['T_thresh_C']:g} °C"),
        (CODA, f"still starts at {by_scen['2050_M']['T_thresh_C']:g} °C"),
        (CODA, f"cooling starting at {by_scen['2050_H']['T_thresh_C']:g} °C"),
        # scenarioMeta.ts, each phrase inside its own scenario's block
        ((META, "2030"), f"assumes summers {warming('2030')} °C warmer"),
        ((META, "2030"), grid_change),
        (
            (META, "2050_L"),
            f"Citywide demand falls {_pct(-change('2050_L', demand))}% and emissions fall {_pct(-change('2050_L', ghg))}%",
        ),
        ((META, "2050_M"), f"needs {_pct(change('2050_M', demand))}% more cooling"),
        ((META, "2050_M"), f"cuts emissions {_pct(-change('2050_M', ghg))}%"),
        ((META, "2050_H"), f"Cooling demand grows {_pct(change('2050_H', demand))}%"),
        ((META, "2050_H"), f"Emissions reach {scen['2050_H']['totals'][ghg] / ghg_tot:.1f} times today's"),
        ((META, "SQ"), f'warming: "Baseline · {years}"'),
        *(((META, k), f'warming: "+{warming(k)} °C summer') for k in scen if k != "SQ"),
        *(((META, k), f'grid: "{grid(k)} g CO₂-eq/kWh') for k in scen),
        *(((META, k), f'comfort: "Cools at {by_scen[k]["T_thresh_C"]:g} °C"') for k in scen),
        *(((META, k), f' · GWP {by_scen[k]["gwp_refrigerant_kgCO2eq_kg"]:g}"') for k in scen),
        *(((META, k), f'stock: "{stock(k)}"') for k in paths),
    ]


def numbers_moved(methods: Path = METHODS, thesis_dir: Path = THESIS_RESULTS) -> list[dict]:
    """SQ city totals after each change: the 2024 thesis, then the methods page's table row by row."""
    text = methods.read_text()
    assert MOVED_HEADING in text, f"{methods.name}: no {MOVED_HEADING!r} heading; the view reads its table"
    rows: list[list[str]] = []
    for line in text.split(MOVED_HEADING, 1)[1].splitlines():
        if line.startswith("|"):
            rows.append([c.strip() for c in line.strip().strip("|").split("|")])
        elif rows:
            break
    header, _rule, *body = rows
    cols = {i: MOVED_COLUMNS[h] for i, h in enumerate(header) if h in MOVED_COLUMNS}
    assert len(cols) == len(MOVED_COLUMNS), f"{methods.name}: the table under {MOVED_HEADING!r} lost a column"
    assert body[0][0] == "v1.1.0 as published", f"{methods.name}: the table must start at v1.1.0, not {body[0][0]!r}"

    thesis = summarise(read_scenario("SQ", thesis_dir))["totals"]
    steps = [{"step": "2024 thesis", "href": THESIS_URL, **{k: thesis[k] for k, _, _ in cols.values()}}]
    for i, row in enumerate(body):
        m = re.fullmatch(r"(?:\+ )?(.+?)(?: \(#(\d+)\))?", row[0])
        assert m, row[0]
        if i == 0:
            href = f"{METHODS_URL}#changes-since-the-2024-thesis"
        else:
            href = f"{REPO_URL}/pull/{m[2]}" if m[2] else f"{METHODS_URL}#how-the-numbers-moved-since-v110"
        steps.append(
            {
                "step": m[1],
                "href": href,
                **{k: round(float(row[c].replace(",", "")) * f, 6) for c, (k, f, _) in cols.items()},
            },
        )
    unnamed = [s["step"] for s in steps if s["step"] not in STEP_LABELS]
    assert not unnamed, f"{methods.name}: add a dashboard label to STEP_LABELS for {unnamed}"
    return [{**s, "label": STEP_LABELS[str(s["step"])]} for s in steps]


def check_numbers_moved(data: dict, methods: Path = METHODS, thesis_dir: Path = THESIS_RESULTS) -> None:
    """The view's steps match the methods page, which starts at v1.1.0 and ends at the committed SQ totals."""
    steps = numbers_moved(methods, thesis_dir)
    assert data.get("numbers_moved") == steps, (
        f"numbers_moved is out of date with {methods.name}: rebuild scenarios.json"
    )
    ends = {
        "v1.1.0": (steps[1], {"E_cooling_kWh": V110_E_COOLING_KWH["SQ"], **V110_SQ}),
        "now": (steps[-1], data["scenarios"]["SQ"]["totals"]),
    }
    wrong = [
        f"{end} {k}: table {row[k] / f:g}, data {round(totals[k] / f, d):g}"
        for end, (row, totals) in ends.items()
        for k, f, d in MOVED_COLUMNS.values()
        if k in totals and round(totals[k] / f, d) != round(row[k] / f, d)
    ]
    assert not wrong, f"{methods.name} {MOVED_HEADING!r} no longer matches the data: {wrong}"


def check_stock_literals(src_dir: Path) -> None:
    """Recompute STOCK_LITERALS from the SQ result CSV (columns scenarios.json leaves out)."""
    with (src_dir / "CDM_results_SQ_full.csv").open() as fh:
        rows = list(csv.DictReader(fh))
    homes = [r for r in rows if classify(r["building_type"])["use"] == "Residential"]
    found = {
        "residents": round(sum(_f(r["population"]) for r in homes)),
        "buildings_thousands": round(sum(_f(r["id_BAG"]) for r in rows) / 1000),
    }
    wrong = {k: (v, found[k]) for k, v in STOCK_LITERALS.items() if found[k] != v}
    assert not wrong, f"page text out of date (shown, computed): {wrong}"


def _scenario_block(text: str, key: str) -> str:
    """The text from this scenario's `KEY: {` (or `"KEY": {`) up to the next scenario's, or "" if it is absent."""

    def start(k: str) -> int:
        quoted = text.find(f'"{k}": {{')
        return quoted if quoted >= 0 else text.find(f"{k}: {{")

    begin = start(key)
    if begin < 0:
        return ""
    return text[begin : min((s for k in SCENARIOS if (s := start(k)) > begin), default=len(text))]


def _read(place: Place) -> str:
    path, key = place if isinstance(place, tuple) else (place, None)
    text = " ".join(path.read_text().split())  # phrases may wrap lines
    return _scenario_block(text, key) if key else text


def self_check(data: dict, params_dir: Path = PARAMETERS) -> None:
    """Fail when the README or the page states a figure the built data no longer gives."""
    figures = page_figures(data, params_dir)
    texts = {place: _read(place) for place, _ in figures}
    missing = [
        f"{place[0].name}[{place[1]}]: {phrase!r}" if isinstance(place, tuple) else f"{place.name}: {phrase!r}"
        for (place, phrase), n in Counter(figures).items()
        if texts[place].count(phrase) < n
    ]
    assert not missing, f"page source no longer shows: {missing}"
    check_numbers_moved(data)
    print(f"self-check OK  {len(figures)} figures in the README and the page match the data")


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Build scenarios.json from the CDM result CSVs.")
    ap.add_argument("--results-dir", type=Path, default=SRC, help="directory holding CDM_results_*.csv")
    ap.add_argument("--out", type=Path, default=OUT, help="output JSON path")
    ap.add_argument("--parameters-dir", type=Path, default=PARAMETERS, help="model parameter directory")
    ap.add_argument(
        "--paper-numbers",
        type=Path,
        default=SRC / "paper_numbers.json",
        help="paper_numbers.json of the same run, for the modelled floor-area share",
    )
    ap.add_argument("--check", action="store_true", help="only self-check the existing --out JSON")
    args = ap.parse_args()

    if args.check:
        self_check(json.loads(args.out.read_text()), args.parameters_dir)
        raise SystemExit(0)

    data = build(args.results_dir, args.paper_numbers)
    check_stock_literals(args.results_dir)
    self_check(data, args.parameters_dir)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(data, separators=(",", ":")) + "\n")
    print(f"wrote {args.out}  ({args.out.stat().st_size / 1024:.1f} kB)")
