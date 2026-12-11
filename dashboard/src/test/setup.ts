import "@testing-library/jest-dom/vitest";
import { configure } from "@testing-library/react";

// findBy*/waitFor give up after 1 s by default, which a loaded CI runner or dev host can exceed.
// Kept under vitest's 5 s testTimeout, so a failing findBy still prints its DOM dump.
configure({ asyncUtilTimeout: 4000 });

// `localStorage` is unreliable across the environments this suite runs in: Node's own global
// is inert without --localstorage-file, and jsdom exposes the property as a getter-only
// accessor, so a plain assignment throws. useTheme persists through it, so install a working
// one with defineProperty, which overwrites either shape.
const store = new Map<string, string>();
Object.defineProperty(globalThis, "localStorage", {
  configurable: true,
  value: {
    get length() {
      return store.size;
    },
    key: (i: number) => [...store.keys()][i] ?? null,
    getItem: (k: string) => store.get(k) ?? null,
    setItem: (k: string, v: string) => {
      store.set(k, String(v));
    },
    removeItem: (k: string) => {
      store.delete(k);
    },
    clear: () => store.clear(),
  } satisfies Storage,
});
