import { cleanup, render, screen } from "@testing-library/react";
import { lazy, Suspense } from "react";
import { afterEach, expect, it, vi } from "vitest";
import { ViewBoundary } from "./ViewBoundary";

afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
});

it("replaces a view whose chunk fails to load with a note and a reload button", async () => {
  // React logs the caught error; keep the test output clean.
  vi.spyOn(console, "error").mockImplementation(() => undefined);
  const Missing = lazy(() =>
    Promise.reject(new Error("Failed to fetch dynamically imported module")),
  );
  render(
    <>
      <ViewBoundary label="the map">
        <Suspense fallback={<p>Loading the map…</p>}>
          <Missing />
        </Suspense>
      </ViewBoundary>
      <p>Rest of the page</p>
    </>,
  );
  expect(await screen.findByRole("status")).toHaveTextContent("Could not show the map.");
  expect(screen.getByRole("button", { name: "Reload" })).toBeVisible();
  expect(screen.getByText("Rest of the page")).toBeVisible();
});
