"""Unit tests for the curated sensitivity-analysis spec table."""

from __future__ import annotations

from typing import TYPE_CHECKING

import matplotlib as mpl

mpl.use("Agg")

import numpy as np
import pandas as pd
import pytest
from matplotlib import pyplot as plt

from cdm import figures_sensitivity
from cdm.readers import load_parameters
from scripts import run_sensitivity as rs

if TYPE_CHECKING:
    from pathlib import Path

PER_UNIT_VARIABLES = {"T_thresh_C", "delta_T_summer_C", rs.PEAK_COOLING_CAP_PARAMETER}
IMPACT_COLUMNS = [
    "Cooling energy demand (kWh/m2)",
    "Electricity use (kWh/m2)",
    "GHG emissions (kg CO2eq/m2)",
    "Material use (kg/m2)",
]


def test_sa_specs_are_well_formed() -> None:
    specs = rs.SA_SPECS
    assert len(specs) == 16
    kinds = {s.kind for s in specs}
    assert kinds == {"global", "cooling_tech", "market_penetration"}
    # exactly one market-penetration and the expected cooling-tech vars
    assert sum(s.kind == "market_penetration" for s in specs) == 1
    ct = {s.variable_name for s in specs if s.kind == "cooling_tech"}
    assert ct == {"SEER", "refrigerant_leakage_rate_relative", "material_density_kg_kW", "average_lifetime_yr"}
    # ranges are ordered start < end
    for s in specs:
        assert s.start < s.end, s.variable_name


def test_global_reference_values_pull_from_scenarios() -> None:
    refs = rs.reference_values_for(
        rs.SASpec("T_thresh_C", "global", 15, 30, "threshold temperature", "°C"),
        global_param_dict={"SQ": {"T_thresh_C": 24.0}, "2050_H": {"T_thresh_C": 26.0}},
    )
    assert refs == {"SQ": 24.0, "2050_H": 26.0}


def test_cooling_tech_reference_values_are_the_per_scenario_mean() -> None:
    # The cooling-tech runner indexes on mean(variable) * multiplier, so the reference is the mean.
    refs = rs.reference_values_for(
        rs.SASpec("SEER", "cooling_tech", 0.5, 3, "SEER", "×"),
        global_param_dict={"SQ": {}, "2050_H": {}},
        cooling_tech_param_dict={
            "SQ": [{"SEER": 3.0}, {"SEER": 5.0}],
            "2050_H": [{"SEER": 4.0}, {"SEER": 8.0}],
        },
    )
    assert refs == {"SQ": 4.0, "2050_H": 6.0}


def test_market_penetration_reference_is_weighted_mpr_percent() -> None:
    # Weighted total market-penetration rate in percent: shares summed per building type,
    # weighted by prevalence, times 100.
    refs = rs.reference_values_for(
        rs.SASpec("market_penetration", "market_penetration", 0, 5.86, "MPR", "%"),
        global_param_dict={"SQ": {}},
        building_type_param_dict={
            "SQ": [
                {"building_type": "res", "cooling_technology_share_A": 0.2, "cooling_technology_share_B": 0.1},
                {"building_type": "office", "cooling_technology_share_A": 0.5, "cooling_technology_share_B": 0.0},
            ],
        },
        building_type_prevalence=pd.Series({"res": 0.75, "office": 0.25}),
    )
    # res: (0.2+0.1)=0.3*0.75=0.225 ; office: 0.5*0.25=0.125 ; sum=0.35 -> 35%
    assert refs["SQ"] == 35.0


@pytest.mark.filterwarnings("ignore:FigureCanvasAgg is non-interactive.*:UserWarning")
@pytest.mark.parametrize("spec", rs.SA_SPECS, ids=lambda s: s.variable_name)
def test_reported_sensitivity_has_the_sign_of_the_response(
    spec: rs.SASpec,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A response that rises with the swept input must report a positive sensitivity at the SQ reference,
    # including for sweeps that start at or cross zero (delta_T_summer_C runs -2..8 around a 0 reference).
    # Interval or bounded-scale inputs report % per unit: a percent change of their value has no meaning.
    assert bool(spec.per_unit) == (spec.variable_name in PER_UNIT_VARIABLES), spec.variable_name
    monkeypatch.setattr(figures_sensitivity, "SA_IMAGE_DIR", str(tmp_path))
    monkeypatch.setattr(plt, "savefig", lambda *_a, **_k: None)
    index = np.linspace(spec.start, spec.end, 21)
    response = 10 + index - spec.start
    sa_results = pd.DataFrame(dict.fromkeys(IMPACT_COLUMNS, response), index=index)
    reference = load_parameters("SQ")["global"][spec.variable_name] if spec.kind == "global" else 1.0

    row = rs.summary_row(spec, sa_results, dict.fromkeys(rs.SCENARIOS, reference))

    assert row["measure"] == (spec.per_unit or "elasticity")
    values = {k: float(v) for k, v in row.items() if k.startswith("sensitivity_")}
    assert len(values) == len(IMPACT_COLUMNS)
    assert all(v > 0 for v in values.values()), row
    if spec.per_unit:
        # Linear response with slope 1 per unit: 100 / (value at the reference) % per unit.
        expected = 100 / (10 + reference - spec.start)
        assert all(v == pytest.approx(expected) for v in values.values()), row
