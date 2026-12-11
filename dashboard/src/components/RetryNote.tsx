import { useLayoutEffect, useRef } from "react";

interface Props {
  /** Shown while the data loads; the status region is mounted with it, so a failure that
   *  follows is announced as a change. */
  loadingText: string;
  failed: boolean;
  retrying: boolean;
  message: string;
  onRetry: () => void;
  /** Takes keyboard focus once the data arrives and the button goes, e.g. "#map-h". */
  focusTarget: string;
}

/** The loading text of a data-driven view, and its failure note with a retry button. */
export function RetryNote({ loadingText, failed, retrying, message, onRetry, focusTarget }: Props) {
  return (
    <div className={failed ? "note" : "loading"}>
      <p role="status">{failed ? message : loadingText}</p>
      {failed && <RetryButton retrying={retrying} onRetry={onRetry} focusTarget={focusTarget} />}
    </div>
  );
}

/** Stays mounted (aria-disabled, "Loading…") during a retry, and on success hands focus to
 *  `focusTarget` so it does not drop to <body> mid-page. */
export function RetryButton({
  retrying,
  onRetry,
  focusTarget,
}: Pick<Props, "retrying" | "onRetry" | "focusTarget">) {
  const ref = useRef<HTMLButtonElement>(null);
  useLayoutEffect(() => {
    const button = ref.current;
    // Also runs when a Suspense fallback for the incoming view hides the button, which can
    // still report focus at that point; focusWhenPresent waits for the target.
    return () => {
      if (button && document.activeElement === button) focusWhenPresent(focusTarget, button);
    };
  }, [focusTarget]);
  return (
    <button
      ref={ref}
      type="button"
      className="iconbtn"
      aria-disabled={retrying}
      onClick={retrying ? undefined : onRetry}
    >
      {retrying ? "Loading…" : "Try again"}
    </button>
  );
}

/** Focus the element once it is in the DOM: a lazy view can mount it a chunk load later.
 *  Gives up after 10 s, or once the reader has focused something other than `from`. */
function focusWhenPresent(selector: string, from: HTMLElement) {
  const tryFocus = () => {
    const active = document.activeElement;
    if (active && active !== document.body && active !== from) return true;
    const el = document.querySelector<HTMLElement>(selector);
    el?.focus();
    return el !== null;
  };
  const obs = new MutationObserver(() => {
    if (tryFocus()) obs.disconnect();
  });
  obs.observe(document.body, { childList: true, subtree: true });
  setTimeout(() => obs.disconnect(), 10_000);
}
