import { useState } from "react";
import { PATHS_2050, SCENARIO_META } from "../lib/scenarioMeta";
import type { ScenarioKey } from "../lib/types";
import { Act } from "./Act";

interface Props {
  scenario: ScenarioKey;
  onChange: (k: ScenarioKey) => void;
}

const CHIP_ORDER: { key: keyof ScenarioMetaAssumptions; label: string }[] = [
  { key: "warming", label: "Warming" },
  { key: "comfort", label: "Comfort" },
  { key: "grid", label: "Grid" },
  { key: "refrigerant", label: "Refrigerant" },
];
type ScenarioMetaAssumptions = (typeof SCENARIO_META)[ScenarioKey]["assumptions"];

/** Act 3 — the signature choice. Three 2050 paths as cards you commit to. One radiogroup
 *  (the same `scenario` state the map and impact charts already read), so it is fully
 *  keyboard-operable and the selection is never colour-alone — the checked card names its
 *  own path and assumptions. The full assumption list sits in a disclosure per card,
 *  outside the radio label so opening it never re-fires the selection. */
export function Fork({ scenario, onChange }: Props) {
  // One state for all three cards: opening "All assumptions" anywhere opens it everywhere,
  // so the paths stay comparable line by line.
  const [assumptionsOpen, setAssumptionsOpen] = useState(false);
  return (
    <Act id="fork" variant="fork" eyebrow="2050 · your choice" labelledBy="fork-h">
      <h2 id="fork-h">Choose the path to 2050</h2>
      <p className="lede">
        Across three illustrative 2050 scenarios, The Hague's cooling emissions span a 12-fold
        range, from a seventh of today's (2.6 kt) to 1.8 times today's (32.3 kt). The gap depends on
        four assumptions: summer warming, indoor comfort limits, grid emissions, and refrigerant
        rules.
      </p>

      <p className="fork__prompt">Pick a scenario; the charts and map below update to match.</p>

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
                  <span className="fork__chips">
                    {CHIP_ORDER.map((c) => (
                      <span className="chip" key={c.key}>
                        <span className="chip__k">{c.label}</span>
                        {m.assumptions[c.key]}
                      </span>
                    ))}
                  </span>
                </label>
                {m.details && (
                  <details
                    className="fork__more"
                    open={assumptionsOpen}
                    onToggle={(e) => setAssumptionsOpen(e.currentTarget.open)}
                  >
                    <summary>All assumptions</summary>
                    <ul>
                      {m.details.map((d) => (
                        <li key={d}>{d}</li>
                      ))}
                    </ul>
                  </details>
                )}
              </div>
            );
          })}
        </div>
      </fieldset>

      {/* One shared gloss for the two chip units that are jargon at first contact; per-chip
          tooltips would bloat cards that need to stay scannable. */}
      <p className="scope-note">
        These are illustrative scenarios, not forecasts. Grid intensity (g CO₂/kWh) is the
        greenhouse-gas emissions per kilowatt-hour of electricity; global warming potential (GWP)
        measures how strongly a refrigerant traps heat compared with CO₂ (higher is worse).
      </p>
    </Act>
  );
}
