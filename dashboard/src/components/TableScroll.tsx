import type { ReactNode } from "react";
import { useOverflow } from "../lib/useOverflow";

/** Horizontal scroll box for a data table. It becomes a named, focusable region only while
 *  the table overflows, so keyboard users can scroll it without meeting an empty tab stop. */
export function TableScroll({ label, children }: { label: string; children: ReactNode }) {
  const [ref, overflowing] = useOverflow<HTMLDivElement>();
  return (
    <div
      ref={ref}
      className="table-scroll"
      {...(overflowing && { tabIndex: 0, role: "region", "aria-label": label })}
    >
      {children}
    </div>
  );
}
