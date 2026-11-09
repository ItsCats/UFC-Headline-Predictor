/** Catches render errors in a page so one malformed response cannot blank the whole app. */
import { Component, type ErrorInfo, type ReactNode } from "react";
import { ApiError } from "../api/client";
import { ErrorPanel } from "./ErrorPanel";

interface State {
  error: Error | null;
}

export class ErrorBoundary extends Component<{ children: ReactNode; resetKey?: string }, State> {
  state: State = { error: null };

  static getDerivedStateFromError(error: Error): State {
    return { error };
  }

  componentDidUpdate(prev: { resetKey?: string }) {
    if (prev.resetKey !== this.props.resetKey && this.state.error) this.setState({ error: null });
  }

  componentDidCatch(error: Error, info: ErrorInfo) {
    // eslint-disable-next-line no-console
    console.error("[ufcp] render error", error, info.componentStack);
  }

  render() {
    const { error } = this.state;
    if (!error) return this.props.children;
    const apiErr = new ApiError({
      status: 0,
      type: error.name || "RenderError",
      component: "frontend/render",
      message: `This page could not be displayed: ${error.message}`,
      hint: "The API response probably does not match what the page expects (see docs/CONTRACTS.md section 7). Check the browser console and the backend version.",
      traceback: error.stack ?? null,
      path: window.location.pathname,
    });
    return <ErrorPanel error={apiErr} title="Display error" onRetry={() => this.setState({ error: null })} />;
  }
}
