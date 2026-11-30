import { PATHS_2050, SCENARIO_META } from "../lib/scenarioMeta";
import type { ScenarioKey } from "../lib/types";
import { Act } from "./Act";

interface Props {
  scenario: ScenarioKey;
  onChange: (k: ScenarioKey) => void;
}

const SPEC_ORDER: { key: keyof ScenarioMetaAssumptions; label: string }[] = [
  { key: "warming", label: "Warming" },
  { key: "comfort", label: "Comfort" },
  { key: "grid", label: "Grid" },
  { key: "refrigerant", label: "Refrigerant" },
  { key: "stock", label: "Buildings" },
];
type ScenarioMetaAssumptions = (typeof SCENARIO_META)[ScenarioKey]["assumptions"];

/** Act 3: three 2050 scenarios as radio cards sharing the page's scenario state. */
export function Fork({ scenario, onChange }: Props) {
  return (
    <Act id="fork" variant="fork" labelledBy="fork-h">
      <h2 id="fork-h">Choose the path to 2050</h2>
      <p className="lede">
        Across three illustrative 2050 scenarios, cooling emissions span a 12-fold range, from a
        seventh of today's (2.6 kt) to 1.8 times today's (32.3 kt). Pick one to update the charts
        and map below.
      </p>

      <fieldset className="fork">
        <legend className="visually-hidden">Path to 2050</legend>
        <div className="fork__paths">
          {PATHS_2050.map((k) => {
            const m = SCENARIO_META[k];
            const checked = scenario === k;
            return (
              <div key={k} className="fork__card" data-path={k}>
                <label className="fork__pick">
                  <input
                    type="radio"
                    name="scenario"
                    value={k}
                    checked={checked}
                    onChange={() => onChange(k)}
                  />
                  <span className="fork__head">
                    <span className="fork__radio" aria-hidden="true" />
                    <span className="fork__short">{m.short}</span>
                    <span className="fork__tag">{m.tagline}</span>
                  </span>
                  <span className="fork__blurb">{m.blurb}</span>
                  <dl className="fork__specs">
                    {SPEC_ORDER.map((c) => {
                      const val = m.assumptions[c.key];
                      if (!val) return null;
                      return (
                        <div className="fork__spec" key={c.key}>
                          <dt>{c.label}</dt>
                          <dd>{val}</dd>
                        </div>
                      );
                    })}
                  </dl>
                </label>
              </div>
            );
          })}
        </div>
      </fieldset>

      <p className="scope-note">
        Illustrative scenarios, not forecasts. Grid intensity (g CO₂/kWh) is emissions per kWh of
        electricity; global warming potential (GWP) measures refrigerant heat trapping relative to
        CO₂ (higher is worse).
      </p>
    </Act>
  );
}
