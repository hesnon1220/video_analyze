// Sends unexpected interface errors to the backend, which scrubs and forwards them.

type Origin = "error" | "promise" | "render";

const MAX_PER_PAGE = 10;
const seen = new Set<string>();

const NOISE =
  /ResizeObserver loop|^Script error\.?$|Failed to fetch|NetworkError|Load failed|network error|The play\(\) request was interrupted|play\(\) failed because|The operation was aborted|signal is aborted/i;

function page(): string {
  const parts = window.location.hash.replace(/^#\/?/, "").split("?")[0].split("/");
  if (parts[0] === "projects") return parts[1] ? parts[2] || "studio" : "projects";
  return parts[0] || "projects";
}

export function reportError(error: unknown, origin: Origin, componentStack = "") {
  const known = error instanceof Error || error instanceof DOMException;
  const kind = known ? error.name || "Error" : "Error";
  const message = known ? String(error.message || "") : typeof error === "string" ? error : "Non-error value thrown";
  const stack = known && "stack" in error ? String(error.stack || "") : "";

  if (origin !== "render") {
    if (kind === "AbortError" || NOISE.test(message)) return;
    if (/(chrome|moz|safari-web)-extension:/.test(stack)) return;
    // Plain errors in Chinese are messages meant for the user, usually from a refused request.
    if (kind === "Error" && /[\u4e00-\u9fff]/.test(message)) return;
  }
  const key = `${kind}:${message}`;
  if (seen.has(key) || seen.size >= MAX_PER_PAGE) return;
  seen.add(key);

  fetch("/api/error-reports/client", {
    method: "POST",
    credentials: "same-origin",
    keepalive: true,
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      kind: kind.slice(0, 80),
      message: message.slice(0, 4000),
      stack: (stack || componentStack).slice(0, 12000),
      page: page().slice(0, 40),
      origin,
    }),
  }).catch(() => undefined);
}

export function installErrorReporting() {
  window.addEventListener("error", (event) => {
    if (event.filename && !event.filename.startsWith(window.location.origin)) return;
    reportError(event.error ?? event.message, "error");
  });
  window.addEventListener("unhandledrejection", (event) => reportError(event.reason, "promise"));
}
