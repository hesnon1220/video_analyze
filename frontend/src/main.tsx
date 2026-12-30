import React from "react";
import ReactDOM from "react-dom/client";
import App from "./App";
import { installErrorReporting, reportError } from "./errorReport";
import "./styles.css";

class ErrorBoundary extends React.Component<{ children: React.ReactNode }, { failed: boolean }> {
  state = { failed: false };

  static getDerivedStateFromError() {
    return { failed: true };
  }

  componentDidCatch(error: Error, info: React.ErrorInfo) {
    reportError(error, "render", info.componentStack || "");
  }

  render() {
    if (!this.state.failed) return this.props.children;
    return (
      <main style={{ maxWidth: 480, margin: "20vh auto", padding: 24 }} data-testid="app-crashed">
        <h2>畫面發生錯誤</h2>
        <p className="placeholder">已儲存的專案不受影響。請重新載入後再試一次。</p>
        <button type="button" onClick={() => window.location.reload()}>
          重新載入
        </button>
      </main>
    );
  }
}

installErrorReporting();

ReactDOM.createRoot(document.getElementById("root")!).render(
  <React.StrictMode>
    <ErrorBoundary>
      <App />
    </ErrorBoundary>
  </React.StrictMode>,
);
