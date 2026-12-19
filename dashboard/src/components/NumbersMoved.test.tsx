import { cleanup, fireEvent, render, screen, within } from "@testing-library/react";
import { afterEach, expect, it } from "vitest";
import scenarios from "../../public/data/scenarios.json";
import type { NumbersMovedStep } from "../lib/types";
import { NUMBERS_MOVED_ID, NumbersMoved, stepChange } from "./NumbersMoved";

const steps = scenarios.numbers_moved as NumbersMovedStep[];

afterEach(() => {
  cleanup();
  window.history.replaceState(null, "", "/");
});

const rows = () =>
  within(screen.getByRole("table", { hidden: true }))
    .getAllByRole("row")
    .slice(1);

it("runs from the 2024 thesis to today's totals, one linked row per change that moved a figure", () => {
  render(<NumbersMoved steps={steps} />);
  const body = rows();
  expect(body[0]).toHaveTextContent("2024 thesis");
  expect(body[0]).toHaveTextContent("start");
  const last = steps.at(-1) as NumbersMovedStep;
  expect(body.at(-1)).toHaveTextContent(`${(last.E_cooling_kWh / 1e6).toFixed(1)} GWh`);
  for (const r of body)
    expect(within(r).getByRole("link", { hidden: true })).toHaveAttribute("href");
  // Refactors that moved nothing are counted, not listed.
  const still = steps.filter(
    (s, i) =>
      i > 0 &&
      s.E_cooling_kWh === steps[i - 1].E_cooling_kWh &&
      s.electricity_kWh === steps[i - 1].electricity_kWh &&
      s.GHG_emissions_total_kgCO2eq === steps[i - 1].GHG_emissions_total_kgCO2eq,
  );
  expect(still.length).toBeGreaterThan(0);
  expect(body).toHaveLength(steps.length - still.length);
  expect(
    screen.getByText(new RegExp(`${still.length} more changes moved none`)),
  ).toBeInTheDocument();
});

it("switches the table to another metric", () => {
  render(<NumbersMoved steps={steps} />);
  fireEvent.click(screen.getByRole("radio", { name: "Emissions", hidden: true }));
  expect(screen.getByRole("columnheader", { name: "Emissions", hidden: true })).toBeInTheDocument();
  expect(rows()[0]).toHaveTextContent("kt CO₂-eq");
});

it("starts closed, and opens when the page links to it", () => {
  const { container, unmount } = render(<NumbersMoved steps={steps} />);
  const details = () => container.querySelector("details") as HTMLDetailsElement;
  expect(details().open).toBe(false);
  window.location.hash = NUMBERS_MOVED_ID;
  fireEvent(window, new HashChangeEvent("hashchange"));
  expect(details().open).toBe(true);
  unmount();
  // A shared link that lands on it opens it on first render.
  const again = render(<NumbersMoved steps={steps} />);
  expect((again.container.querySelector("details") as HTMLDetailsElement).open).toBe(true);
});

it.each([
  [100, 170.6, "+71%"],
  [100, 89.6, "−10%"],
  [100, 99.4, "−0.6%"],
  [100, 100.3, "+0.3%"],
])("stepChange(%d, %d) is %s", (from, to, want) => {
  expect(stepChange(from, to)).toBe(want);
});
