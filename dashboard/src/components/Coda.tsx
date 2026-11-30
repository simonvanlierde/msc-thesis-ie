import { pct } from "../lib/format";
import { SCENARIO_META, scenarioLabel } from "../lib/scenarioMeta";
import { officeHeadline } from "../lib/transform";
import type { ScenarioKey, ScenariosData } from "../lib/types";
import { Act } from "./Act";

interface Props {
  data: ScenariosData;
  scenario: ScenarioKey;
}

// Which of the fork's levers each 2050 path pulls, phrased from that path's own
// assumptions (scenarioMeta).
const LEVERS: Partial<Record<ScenarioKey, string>> = {
  "2050_L":
    "a near-clean grid, zero-GWP refrigerants, comfort set at 26 °C, and a smaller old office stock",
  "2050_M": "a cleaner grid and low-GWP refrigerants, while indoor cooling still starts at 25 °C",
  "2050_H":
    "grid cleanup stalling at 2030 levels, refrigerants at the EU F-gas ceiling, and cooling starting at 23 °C",
};

/** Closing section after the detail views: recaps the active scenario's levers and
 *  links to the thesis, dataset, and model code. */
export function Coda({ data, scenario }: Props) {
  const h = officeHeadline(data.scenarios.SQ.archetypes);
  const lever = LEVERS[scenario];
  return (
    <Act id="coda" variant="coda" path={scenario} labelledBy="coda-h">
      <h2 id="coda-h" className="visually-hidden">
        Summary and links
      </h2>
      <p className="hero__headline">
        Warmer summers are set. Cooling emissions depend on the <em>grid</em>, the{" "}
        <em>refrigerant</em>, and the <em>thermostat</em>.
      </p>
      <p className="lede">
        {lever ? (
          <>
            You selected <strong>{scenarioLabel(scenario)}</strong>: {lever}. Across the three 2050
            scenarios, emissions span a 12-fold range, from a seventh of today's to 1.8 times
            today's.
          </>
        ) : (
          <>
            You selected <strong>{scenarioLabel(scenario)}</strong> (
            {SCENARIO_META[scenario].tagline.toLowerCase()}). The three 2050 scenarios above span a
            12-fold range in emissions depending on grid cleanup, refrigerants, building stock, and
            comfort limits.
          </>
        )}
      </p>
      <p className="lede">
        Offices are the fastest place to start: cutting cooling demand or cleaning up systems in{" "}
        {pct(h.areaShare, 1, 0)} of the city's floor area reaches {pct(h.ghgShare, 1, 0)} of today's
        cooling emissions.
      </p>
      <p className="coda__links">
        <a href="https://repository.tudelft.nl/record/uuid:32222863-536f-464a-b8c6-6c2283a7249a">
          Read the 2024 thesis
        </a>
        <a href="https://doi.org/10.5281/zenodo.8344580">Explore the 2024 dataset on Zenodo</a>
        <a href="https://github.com/simonvanlierde/msc-thesis-ie">View the model code on GitHub</a>
      </p>
    </Act>
  );
}
