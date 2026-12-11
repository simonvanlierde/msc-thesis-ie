import { num, pct } from "../lib/format";
import type { Palette } from "../lib/palette";
import { scenarioLabel as rowLabel } from "../lib/scenarioMeta";
import { STAGE_ORDER } from "../lib/transform";
import type { ScenarioKey, ScenariosData } from "../lib/types";
import { Legend } from "./Legend";
import { TableScroll } from "./TableScroll";

interface Props {
  data: ScenariosData;
  scenario: ScenarioKey;
  palette: Palette;
}

/**
 * Life-cycle GHG by stage, one stacked bar per scenario — the comparison that matters
 * down here: how the chosen path's climate impact is composed, next to today and the
 * other futures. HTML rows (not SVG), so the labels hold text size on every screen.
 */
export function LcaView({ data, scenario, palette }: Props) {
  const order = data.meta.scenario_order;
  const stageLabels = data.meta.ghg_stages;

  const rows = order.map((k) => {
    const stages = data.scenarios[k].lca_by_stage;
    const total = STAGE_ORDER.reduce((t, st) => t + stages[st], 0) / 1e6; // kt
    return { k, stages, total };
  });
  const max = Math.max(...rows.map((r) => r.total));

  const stageLegend = STAGE_ORDER.map((st) => ({
    color: palette.stage[st],
    label: stageLabels[st],
  }));

  const summary = rows.map((r) => `${rowLabel(r.k)} ${num(r.total, 1)} kt CO₂-eq`).join("; ");

  return (
    <section id="impact" aria-labelledby="impact-h">
      <h3 id="impact-h">Life-cycle climate impact</h3>
      <p className="lede">
        Electricity accounts for most cooling emissions today. With a cleaner grid, manufacturing
        makes up more of the total. In the 2050 scenarios, material-depletion impacts reach 3.1 to
        4.0 times today's as more buildings install cooling.
      </p>

      <figure
        className="figure"
        aria-label={`Life-cycle greenhouse-gas emissions by scenario, in kilotonnes CO2-equivalent: ${summary}. Selected: ${rowLabel(scenario)}.`}
      >
        <div className="lca__rows">
          {rows.map((r) => {
            const isActive = r.k === scenario;
            return (
              <div key={r.k} className={`lca__row${isActive ? " lca__row--active" : ""}`}>
                <span className="lca__label">
                  {rowLabel(r.k)}
                  {isActive && <span className="lca__chosen"> · your path</span>}
                </span>
                <span className="lca__track">
                  <span className="lca__stack" style={{ width: `${(r.total / max) * 100}%` }}>
                    {STAGE_ORDER.map((st) => {
                      const tip = `${stageLabels[st]} · ${num(r.stages[st] / 1e6, 1)} kt CO₂-eq (${pct(r.stages[st] / 1e6, r.total, 0)})`;
                      // Focusable so keyboard users get the same tooltip as a pointer hover.
                      return (
                        <span
                          key={st}
                          className="lca__seg"
                          style={{ flexGrow: r.stages[st], background: palette.stage[st] }}
                          role="img"
                          aria-label={tip}
                          // biome-ignore lint/a11y/noNoninteractiveTabindex: the tooltip must open on keyboard focus too
                          tabIndex={0}
                          data-tip={tip}
                        />
                      );
                    })}
                  </span>
                </span>
                <span className="lca__value">{num(r.total, 1)}</span>
              </div>
            );
          })}
        </div>
        <Legend items={stageLegend} title="Life-cycle stage" />
        <figcaption>
          Annual emissions in kt CO₂-eq. Open the table for values by life-cycle stage.
        </figcaption>
      </figure>

      <details className="datatable">
        <summary>Data table: emissions by life-cycle stage and scenario</summary>
        <TableScroll label="Life-cycle climate impact data">
          <table>
            <caption>Life-cycle GHG emissions by stage (kt CO₂-eq per year)</caption>
            <thead>
              <tr>
                <th scope="col">Scenario</th>
                {STAGE_ORDER.map((st) => (
                  <th scope="col" key={st}>
                    {stageLabels[st]}
                  </th>
                ))}
                <th scope="col">Total</th>
              </tr>
            </thead>
            <tbody>
              {rows.map((r) => (
                <tr key={r.k}>
                  <th scope="row">{rowLabel(r.k)}</th>
                  {STAGE_ORDER.map((st) => (
                    <td key={st}>{num(r.stages[st] / 1e6, 1)}</td>
                  ))}
                  <td>{num(r.total, 1)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </TableScroll>
      </details>
    </section>
  );
}
