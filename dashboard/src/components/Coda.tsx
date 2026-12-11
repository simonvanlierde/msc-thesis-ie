import { SCENARIO_META, scenarioLabel } from "../lib/scenarioMeta";
import type { ScenarioKey } from "../lib/types";
import { Act } from "./Act";

interface Props {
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

/** Closing section: recaps the active scenario's levers. The thesis, dataset and code
 *  links live in the footer just below. */
export function Coda({ scenario }: Props) {
  const lever = LEVERS[scenario];
  return (
    <Act id="coda" variant="coda" path={scenario} labelledBy="coda-h">
      <h2 id="coda-h" className="visually-hidden">
        Summary
      </h2>
      <p className="hero__headline">
        Cooling emissions depend on the <em>grid</em>, the <em>refrigerant</em>, and the{" "}
        <em>thermostat</em>.
      </p>
      <p className="lede">
        {lever ? (
          <>
            Selected: <strong>{scenarioLabel(scenario)}</strong> ({lever}).
          </>
        ) : (
          <>
            Selected: <strong>{scenarioLabel(scenario)}</strong> (
            {SCENARIO_META[scenario].tagline.toLowerCase()}).
          </>
        )}
      </p>
    </Act>
  );
}
