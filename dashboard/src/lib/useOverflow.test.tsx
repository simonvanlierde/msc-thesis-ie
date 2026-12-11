import { act, render, screen } from "@testing-library/react";
import { afterEach, expect, it, vi } from "vitest";
import { TableScroll } from "../components/TableScroll";

afterEach(() => vi.unstubAllGlobals());

it("makes the table box a focusable region only while its table overflows", () => {
  let fire: () => void = vi.fn();
  vi.stubGlobal(
    "ResizeObserver",
    class {
      constructor(cb: () => void) {
        fire = cb;
      }
      observe = vi.fn();
      disconnect = vi.fn();
    },
  );
  const { container } = render(
    <TableScroll label="Scenario totals">
      <table />
    </TableScroll>,
  );
  const box = container.firstElementChild as HTMLElement;
  expect(box).not.toHaveAttribute("tabindex");
  expect(screen.queryByRole("region")).toBeNull();

  Object.defineProperty(box, "clientWidth", { configurable: true, value: 300 });
  Object.defineProperty(box, "scrollWidth", { configurable: true, value: 500 });
  act(() => fire());
  expect(screen.getByRole("region", { name: "Scenario totals" })).toHaveAttribute("tabindex", "0");

  Object.defineProperty(box, "scrollWidth", { configurable: true, value: 300 });
  act(() => fire());
  expect(screen.queryByRole("region")).toBeNull();
});
