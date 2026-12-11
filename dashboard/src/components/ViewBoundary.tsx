import { Component, type ReactNode } from "react";

interface Props {
  /** What the view shows, e.g. "the map". */
  label: string;
  /** Replaces the default note, e.g. for a page-wide failure. */
  fallback?: ReactNode;
  children: ReactNode;
}

/** Catches a view that fails to load or render (a chunk gone after a redeploy, MapLibre
 *  without WebGL), so the rest of the page stays usable. */
export class ViewBoundary extends Component<Props, { failed: boolean }> {
  state = { failed: false };

  static getDerivedStateFromError() {
    return { failed: true };
  }

  render() {
    if (!this.state.failed) return this.props.children;
    if (this.props.fallback) return this.props.fallback;
    return (
      <div className="note">
        <p role="status">Could not show {this.props.label}. Reload the page to try again.</p>
        <button type="button" className="iconbtn" onClick={() => window.location.reload()}>
          Reload
        </button>
      </div>
    );
  }
}
