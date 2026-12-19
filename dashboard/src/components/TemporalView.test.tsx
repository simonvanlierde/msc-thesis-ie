import { cleanup, render, screen } from "@testing-library/react";
import { afterEach, expect, it, vi } from "vitest";
import temporal from "../../public/data/temporal.json";
import { getPalette } from "../lib/palette";
import type { TemporalData } from "../lib/types";
import { TemporalView } from "./TemporalView";

type ChartProps = {
  axisBottom: { legend: string; tickValues: string[]; format: (v: string) => string };
};
const charts: ChartProps[] = [];
vi.mock("@nivo/line", () => ({
  ResponsiveLine: (props: ChartProps) => {
    charts.push(props);
    return null;
  },
}));

const heading = /When cooling is needed/;

afterEach(() => {
  charts.length = 0;
  cleanup();
  vi.unstubAllGlobals();
});

it("keeps the temporal data available without ResizeObserver", () => {
  vi.stubGlobal("ResizeObserver", undefined);
  render(
    <TemporalView
      temporal={temporal as TemporalData}
      scenario="SQ"
      elec={{ residential: 1, office: 1 }}
      palette={getPalette("light")}
    />,
  );
  expect(screen.getByRole("heading", { name: heading })).toBeVisible();
  expect(screen.getAllByRole("table", { hidden: true })).toHaveLength(2);
});

/** The SQ data with its heatwave moved to start at `start` (hourly, same length). */
function withHeatwaveFrom(start: string): TemporalData {
  const data = structuredClone(temporal) as TemporalData;
  const hw = data.by_scenario.SQ.heatwave;
  const t0 = Date.parse(`${start}Z`);
  hw.dates = hw.dates.map((_, i) => new Date(t0 + i * 3_600_000).toISOString().slice(0, 16));
  return data;
}

it.each([
  ["2023-06-29T02:00", "29 Jun – 6 Jul 2023", ["30 Jun", "1 Jul", "2 Jul", "3 Jul"]],
  ["2023-12-28T00:00", "28 Dec 2023 – 3 Jan 2024", ["28 Dec", "29 Dec", "30 Dec", "31 Dec"]],
])("labels a heatwave week from %s with both ends' months", (start, week, firstTicks) => {
  render(
    <TemporalView
      temporal={withHeatwaveFrom(start)}
      scenario="SQ"
      elec={{ residential: 1, office: 1 }}
      palette={getPalette("light")}
    />,
  );
  expect(screen.getAllByText(new RegExp(week)).length).toBeGreaterThan(0);
  const { legend, tickValues, format } = charts[1].axisBottom;
  expect(legend).toBe(week);
  // one tick per midnight, shown as the bare date
  expect(tickValues.map(format).slice(0, 4)).toEqual(firstTicks);
  expect(tickValues.every((t) => t.endsWith(" 00:00"))).toBe(true);
});

it("says a future scenario's week is past weather with that scenario applied", () => {
  const props = { temporal: temporal as TemporalData, elec: { residential: 1, office: 1 } };
  const { rerender } = render(
    <TemporalView {...props} scenario="SQ" palette={getPalette("light")} />,
  );
  expect(screen.queryByText(/2023 weather\./)).toBeNull();
  rerender(<TemporalView {...props} scenario="2050_M" palette={getPalette("light")} />);
  expect(screen.getByText(/2023 weather\./)).toBeVisible();
  expect(
    screen.getByText(/keeps past dates: it is not a forecast/, { exact: false }),
  ).toBeInTheDocument();
});
