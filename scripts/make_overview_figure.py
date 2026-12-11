"""Generate the headline scenario-overview figure used in the README.

Reads the aggregated model results from ``data/output/`` and plots total cooling
energy demand (with each building's hourly demand capped at its 98th percentile) and total
greenhouse-gas emissions across the modelled scenarios.

Run from the repository root:

    uv run python -m scripts.make_overview_figure
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
# Defaults reproduce the committed README figure from the reference results.
DEFAULT_INPUT_DIR = REPO_ROOT / "data" / "output"
DEFAULT_FIGURE_PATH = REPO_ROOT / "docs" / "scenario_overview.png"

# Scenario file suffix -> human-readable label (in display order).
SCENARIOS = {
    "SQ": "Current",
    "2030": "2030",
    "2050_L": "2050\nLow",
    "2050_M": "2050\nMid",
    "2050_H": "2050\nHigh",
}


def load_scenario_totals(input_dir: Path, subset: str = "full") -> pd.DataFrame:
    """Aggregate each scenario's results into stock-wide totals."""
    rows = []
    for suffix, label in SCENARIOS.items():
        df = pd.read_csv(input_dir / f"CDM_results_{suffix}_{subset}.csv")
        rows.append(
            {
                "scenario": label,
                "cooling_demand_GWh": df["E_cooling_capped_at_98th_percentile_kWh"].sum() / 1e6,
                "ghg_emissions_ktonne": df["GHG_emissions_total_kgCO2eq"].sum() / 1e6,
            },
        )
    return pd.DataFrame(rows)


def main() -> None:
    """Build the two-panel scenario-overview figure and save it as a PNG."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=DEFAULT_INPUT_DIR,
        help="Directory holding the CDM_results_*.csv files.",
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_FIGURE_PATH, help="Output PNG path.")
    parser.add_argument("--subset", default="full", help="Building subset of the result files: full or sample.")
    args = parser.parse_args()

    totals = load_scenario_totals(args.input_dir, args.subset)

    fig, (ax_demand, ax_ghg) = plt.subplots(1, 2, figsize=(10, 4.2))

    ax_demand.bar(totals["scenario"], totals["cooling_demand_GWh"], color="#2b6cb0")
    ax_demand.set_title("Annual cooling demand, capped at the 98th percentile")
    ax_demand.set_ylabel("GWh per year")

    ax_ghg.bar(totals["scenario"], totals["ghg_emissions_ktonne"], color="#c05621")
    ax_ghg.set_title("Cooling-related GHG emissions")
    ax_ghg.set_ylabel("kilotonne CO₂-eq per year")

    for ax in (ax_demand, ax_ghg):
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.3)

    fig.suptitle(
        "Cooling demand and emissions in The Hague across scenarios",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=150, bbox_inches="tight")
    print(f"Saved figure to {args.output}")  # noqa: T201 -- intentional user-facing console output


if __name__ == "__main__":
    main()
