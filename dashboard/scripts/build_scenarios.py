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
# ruff: noqa: D103, E741, EXE001, PLR2004, S101, T201
from __future__ import annotations

import csv
import json
import tomllib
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


def build(src_dir: Path) -> dict:
    scenarios = {}
    for key, label in SCENARIOS.items():
        rows = read_scenario(key, src_dir)
        scenarios[key] = {"label": label, **summarise(rows), "archetypes": rows}
    return {
        "meta": {
            "source": "Cooling demand model run, results/CDM_results_*.csv",
            "ghg_stages": GHG_STAGES,
            "categories": {k: {"label": l, "unit": u} for k, (l, u) in CATEGORIES.items()},
            "scenario_order": list(SCENARIOS),
        },
        "scenarios": scenarios,
    }


# Figures the page states as literal text (TodayHero.tsx, HowItWorks.tsx), as shown there.
# self_check recomputes each one; when the model moves, update the component and this table.
PAGE_LITERALS = {
    "unmet_demand_pct": 54,  # "54%" of cooling demand goes unmet
    "unmet_demand_GWh": 283,  # "283 GWh of heat stays indoors"
    "homes_without_cooling_pct": 85,  # "about 85% of Hague homes have no active cooling"
    "residential_area_cooled_pct": 15,  # "15% of residential floor area has cooling"
    "office_area_cooled_pct": 73,  # "vs 73% of offices"
    "ghg_electricity_pct": 85,  # GHG tile: electricity (85%)
    "ghg_refrigerant_pct": 12,  # refrigerant leaks (12%)
    "ghg_equipment_pct": 3,  # making and scrapping the machines (3%)
    "grid_g_per_kWh": 262,  # "2025 Dutch grid (262 g CO₂-eq/kWh)"
    "weather_years": (2021, 2025),  # "2021-2025 KNMI weather"
    "seer_range": (2.5, 7.5),  # "2.5-7.5" SEER today
    "technologies": 6,  # "six active cooling technologies"
    "capacity_percentile": 98,  # "sized to cover 98% of cooling hours"
}
# From the CSV columns scenarios.json does not carry; checked only when building.
STOCK_LITERALS = {
    "residents": 486_143,  # MODELLED_RESIDENTS: residential population in the SQ stock
    "buildings_thousands": 64,  # "~64,000 buildings"
}


def _pct(x: float) -> int:
    """Round a share to a whole percent the way the page shows it (half up)."""
    return int(100 * x + 0.5)


def _market_penetration(params_dir: Path) -> dict[str, float]:
    """SQ share of floor area with installed cooling, per building type (the model's total_MPR)."""
    with (params_dir / "parameters_building_type.csv").open() as fh:
        return {
            r["building_type"]: sum(float(v) for k, v in r.items() if k.startswith("cooling_technology_share"))
            for r in csv.DictReader(fh)
            if r["scenario"] == "SQ"
        }


def check_page_literals(data: dict, params_dir: Path) -> None:
    """Recompute every PAGE_LITERALS figure from the built data and the model parameters."""
    sq = data["scenarios"]["SQ"]
    rows, totals, stages = sq["archetypes"], sq["totals"], sq["lca_by_stage"]
    mpr = _market_penetration(params_dir)
    params = tomllib.loads((params_dir / "parameters.toml").read_text())["base"]
    with (params_dir / "parameters_cooling_technology.csv").open() as fh:
        seer = [float(r["SEER"]) for r in csv.DictReader(fh) if r["scenario"] == "SQ"]

    demand = totals["E_cooling_kWh"]
    unmet = sum(r["E_cooling_kWh"] * (1 - mpr[r["building_type"]]) for r in rows)

    def cooled_area(use: str) -> float:
        sub = [r for r in rows if r["use"] == use]
        return sum(r["floor_area_m2"] * mpr[r["building_type"]] for r in sub) / sum(r["floor_area_m2"] for r in sub)

    ghg = totals["GHG_emissions_total_kgCO2eq"]
    found = {
        "unmet_demand_pct": _pct(unmet / demand),
        "unmet_demand_GWh": round(unmet / 1e6),
        "homes_without_cooling_pct": _pct(1 - cooled_area("Residential")),
        "residential_area_cooled_pct": _pct(cooled_area("Residential")),
        "office_area_cooled_pct": _pct(cooled_area("Office")),
        "ghg_electricity_pct": _pct(stages["electricity"] / ghg),
        "ghg_refrigerant_pct": _pct(stages["refrigerant_leaks"] / ghg),
        "ghg_equipment_pct": _pct((stages["production_phase"] + stages["EoL_phase"]) / ghg),
        "grid_g_per_kWh": round(1000 * stages["electricity"] / totals["electricity_kWh"]),
        "weather_years": (int(params["weather_data_start_year"]), int(params["weather_data_end_year"])),
        "seer_range": (min(seer), max(seer)),
        "technologies": len(seer),
        "capacity_percentile": int(params["peak_cooling_percentile_cap"]),
    }
    wrong = {k: (v, found[k]) for k, v in PAGE_LITERALS.items() if found[k] != v}
    assert not wrong, f"page text out of date (shown, computed): {wrong}"


PAGE_SOURCES = [REPO / "dashboard" / "src" / "components" / name for name in ("TodayHero.tsx", "HowItWorks.tsx")]


def _as_shown(key: str, value: object) -> list[str]:
    """Each place the page writes a PAGE_LITERALS value, with enough context to match that place only."""
    if isinstance(value, tuple):
        return [f"{value[0]:g}\N{EN DASH}{value[1]:g}"]
    shown = {
        "unmet_demand_pct": [f'value: "{value}%"', f"{value}% goes unmet"],
        "unmet_demand_GWh": [f"so {value} GWh"],
        "homes_without_cooling_pct": [f"about {value}% of Hague homes"],
        "residential_area_cooled_pct": [f'fig: "{value}%"'],
        "office_area_cooled_pct": [f"vs {value}% of offices"],
        "ghg_electricity_pct": [f"electricity ({value}%)"],
        "ghg_refrigerant_pct": [f"refrigerant leaks ({value}%)"],
        "ghg_equipment_pct": [f"the machines ({value}%)"],
        "grid_g_per_kWh": [f"({value} g"],
        "technologies": [f"{'six' if value == 6 else value} active cooling technologies"],
        "capacity_percentile": [f'fig: "{value}%"', f"cover {value}% of cooling hours"],
    }
    return shown[key]


def check_page_text() -> None:
    """Every PAGE_LITERALS value must still appear where the page source shows it, so the two cannot drift."""
    text = "".join(path.read_text() for path in PAGE_SOURCES)
    missing = [phrase for k, v in PAGE_LITERALS.items() for phrase in _as_shown(k, v) if phrase not in text]
    assert not missing, f"page source no longer shows: {missing}"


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


def self_check(data: dict, params_dir: Path = PARAMETERS) -> None:
    """Reproduce the README headline findings and the page's literal figures from the built data.

    Deliberate tripwire: the bounds encode The Hague's published office shares, so this fails
    loudly if the model, parameters or city change the results. Loosen it if that is intended.
    """
    check_page_literals(data, params_dir)
    sq = data["scenarios"]["SQ"]["archetypes"]
    area = sum(r["floor_area_m2"] for r in sq)
    demand = sum(r["E_cooling_kWh"] for r in sq)
    ghg = sum(r["GHG_emissions_total_kgCO2eq"] for r in sq)
    off = [r for r in sq if r["use"] == "Office"]

    def share(sub: list[float], tot: float) -> float:
        return sum(sub) / tot

    office_area = share([r["floor_area_m2"] for r in off], area)
    office_demand = share([r["E_cooling_kWh"] for r in off], demand)
    office_ghg = share([r["GHG_emissions_total_kgCO2eq"] for r in off], ghg)

    # README: offices ~11% of floor area, ~54% of demand, ~79% of GHG.
    assert 0.09 < office_area < 0.13, f"office area share {office_area:.2%}"
    assert 0.50 < office_demand < 0.58, f"office demand share {office_demand:.2%}"
    assert 0.75 < office_ghg < 0.84, f"office GHG share {office_ghg:.2%}"
    print(f"self-check OK  offices: {office_area:.0%} area, {office_demand:.0%} demand, {office_ghg:.0%} GHG")


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Build scenarios.json from the CDM result CSVs.")
    ap.add_argument("--results-dir", type=Path, default=SRC, help="directory holding CDM_results_*.csv")
    ap.add_argument("--out", type=Path, default=OUT, help="output JSON path")
    ap.add_argument("--parameters-dir", type=Path, default=PARAMETERS, help="model parameter directory")
    ap.add_argument("--check", action="store_true", help="only self-check the existing --out JSON")
    args = ap.parse_args()

    check_page_text()
    if args.check:
        self_check(json.loads(args.out.read_text()), args.parameters_dir)
        raise SystemExit(0)

    data = build(args.results_dir)
    check_stock_literals(args.results_dir)
    self_check(data, args.parameters_dir)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(data, separators=(",", ":")) + "\n")
    print(f"wrote {args.out}  ({args.out.stat().st_size / 1024:.1f} kB)")
