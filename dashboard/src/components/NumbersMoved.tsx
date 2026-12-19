import { useEffect, useState } from "react";
import { gwh, ktCO2 } from "../lib/format";
import { REPO_URL } from "../lib/links";
import type { NumbersMovedStep } from "../lib/types";
import { Segmented } from "./Segmented";
import { TableScroll } from "./TableScroll";

export const NUMBERS_MOVED_ID = "numbers-moved";
const METHODS_TABLE = `${REPO_URL}/blob/main/docs/methods.md#how-the-numbers-moved-since-v110`;

type Metric = "E_cooling_kWh" | "electricity_kWh" | "GHG_emissions_total_kgCO2eq";
const METRICS: { value: Metric; label: string; format: (v: number) => string }[] = [
  { value: "E_cooling_kWh", label: "Cooling demand", format: gwh },
  { value: "electricity_kWh", label: "Electricity", format: gwh },
  { value: "GHG_emissions_total_kgCO2eq", label: "Emissions", format: ktCO2 },
];

/** "+71%" / "−0.6%": one decimal under 2%, so a small step does not read as no change. */
export function stepChange(from: number, to: number): string {
  const p = ((to - from) / from) * 100;
  const s = Math.abs(p).toFixed(Math.abs(p) < 2 ? 1 : 0);
  return `${p < 0 ? "−" : "+"}${s}%`;
}

const opensHere = () => window.location.hash === `#${NUMBERS_MOVED_ID}`;

/** Today's (SQ) city totals after each change since the 2024 thesis, from scenarios.json's
 *  numbers_moved. Closed by default so the phone page stays short; a link to its id opens it. */
export function NumbersMoved({ steps }: { steps: NumbersMovedStep[] }) {
  const [metric, setMetric] = useState<Metric>("E_cooling_kWh");
  const [open, setOpen] = useState(opensHere);
  useEffect(() => {
    const onHash = () => opensHere() && setOpen(true);
    window.addEventListener("hashchange", onHash);
    return () => window.removeEventListener("hashchange", onHash);
  }, []);

  const { label, format } = METRICS.find((m) => m.value === metric) ?? METRICS[0];
  // Steps that moved none of the three figures (refactors, speed-ups) stay on the methods page.
  const shown = steps.filter(
    (s, i) => i === 0 || METRICS.some((m) => s[m.value] !== steps[i - 1][m.value]),
  );
  const hidden = steps.length - shown.length;

  return (
    <details
      id={NUMBERS_MOVED_ID}
      className="datatable moved"
      open={open}
      onToggle={(e) => setOpen(e.currentTarget.open)}
    >
      <summary>How the numbers moved since the 2024 thesis</summary>
      <Segmented
        name="moved-metric"
        legend="Shown"
        options={METRICS}
        value={metric}
        onChange={setMetric}
      />
      <TableScroll label="How the numbers moved">
        <table>
          <caption>
            {label} today, whole city, after each change. Each row adds one change to the row above.
          </caption>
          <thead>
            <tr>
              <th scope="col">Step</th>
              <th scope="col">{label}</th>
              <th scope="col">Change</th>
            </tr>
          </thead>
          <tbody>
            {shown.map((s, i) => (
              <tr key={s.step}>
                <th scope="row">
                  <a href={s.href}>{s.step}</a>
                </th>
                <td>{format(s[metric])}</td>
                <td>{i === 0 ? "start" : stepChange(shown[i - 1][metric], s[metric])}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </TableScroll>
      <p className="scope-note">
        {hidden > 0 && `${hidden} more changes moved none of these figures. `}
        The <a href={METHODS_TABLE}>methods page</a> lists every step with floor area and peaks.
      </p>
    </details>
  );
}
