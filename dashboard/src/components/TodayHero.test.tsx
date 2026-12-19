import { cleanup, render, screen } from "@testing-library/react";
import { afterEach, expect, it } from "vitest";
import scenarios from "../../public/data/scenarios.json";
import type { ScenariosData } from "../lib/types";
import { TodayHero } from "./TodayHero";

afterEach(cleanup);

const withThesisDemand = (kWh: number): ScenariosData => {
  const data = structuredClone(scenarios) as ScenariosData;
  (data.numbers_moved ?? [])[0].E_cooling_kWh = kWh;
  return data;
};

it.each([
  ["below", 2, "50% below"],
  ["above", 0.5, "100% above"],
])("says how far demand is %s the thesis", (_, ratio, text) => {
  const data = withThesisDemand(scenarios.scenarios.SQ.totals.E_cooling_kWh * ratio);
  render(<TodayHero data={data} />);
  expect(screen.getByText(new RegExp(`Demand is ${text} the 2024 thesis`))).toBeVisible();
  expect(screen.getByRole("link", { name: "how the numbers moved" })).toHaveAttribute(
    "href",
    "#numbers-moved",
  );
});

it("leaves the comparison out when the data has no thesis step", () => {
  const data = structuredClone(scenarios) as ScenariosData;
  data.numbers_moved = undefined;
  render(<TodayHero data={data} />);
  expect(screen.queryByText(/2024 thesis/)).toBeNull();
});
