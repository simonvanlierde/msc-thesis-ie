import { PATHS_2050, SCENARIO_META, scenarioLabel } from "../lib/scenarioMeta";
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

/** "Cools at 26 °C · 29 g/kWh · GWP 0": the comfort, grid and refrigerant levers, short. */
function summary(a: ScenarioMetaAssumptions): string {
  const gwp = a.refrigerant.split(" · ").at(-1);
  return [a.comfort, a.grid.replace(" CO₂-eq", "").replace(" (stalls)", ""), gwp].join(" · ");
}

/** Act 3: three 2050 scenarios as radio cards sharing the page's scenario state. */
export function Fork({ scenario, onChange }: Props) {
  return (
    <Act id="fork" variant="fork" labelledBy="fork-h">
      <h2 id="fork-h">Choose the path to 2050</h2>
      <p className="lede">
        Cooling emissions vary 12-fold across these three paths: possible futures, not forecasts.
        Your choice updates the charts and map below.
      </p>

      <fieldset className="fork">
        <legend className="visually-hidden">Path to 2050</legend>
        {/* A shared link or the detail switcher can pick Today or 2030; say so rather than
            leave the cards looking unanswered. */}
        {!PATHS_2050.includes(scenario) && (
          <p className="note fork__note">Showing {scenarioLabel(scenario)} – pick a 2050 path.</p>
        )}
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
                    {/* Phone: a closed card shows its three levers in place of the tagline,
                        so the paths compare without opening each one. */}
                    <span className="fork__summary">{summary(m.assumptions)}</span>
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

      <p className="scope-note">GWP: a refrigerant's warming effect relative to CO₂.</p>
    </Act>
  );
}
