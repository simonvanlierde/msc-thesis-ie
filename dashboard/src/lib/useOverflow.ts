import { useEffect, useRef, useState } from "react";

/**
 * True while the element's content is wider than the element itself. Watches the element
 * and its first child, so it updates when a closed <details> opens or the content changes
 * width without the container resizing.
 */
export function useOverflow<T extends HTMLElement>() {
  const ref = useRef<T | null>(null);
  const [overflowing, setOverflowing] = useState(false);

  useEffect(() => {
    const el = ref.current;
    if (!el || typeof ResizeObserver === "undefined") return;
    const obs = new ResizeObserver(() => setOverflowing(el.scrollWidth > el.clientWidth));
    obs.observe(el);
    if (el.firstElementChild) obs.observe(el.firstElementChild);
    return () => obs.disconnect();
  }, []);

  return [ref, overflowing] as const;
}
