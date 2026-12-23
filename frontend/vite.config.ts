import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

const proxyTarget = process.env.VITE_PROXY_TARGET || "http://127.0.0.1:18080";
const host = process.env.VITE_HOST || "127.0.0.1";

export default defineConfig({
  plugins: [react()],
  server: {
    host,
    port: 15173,
    strictPort: true,
    allowedHosts: ["frontend", "localhost", "127.0.0.1"],
    proxy: {
      "/api": {
        target: proxyTarget,
        changeOrigin: true,
        timeout: 3_600_000,
        proxyTimeout: 3_600_000,
      },
      "/docs": {
        target: proxyTarget,
        changeOrigin: true,
      },
      "/openapi.json": {
        target: proxyTarget,
        changeOrigin: true,
      },
    },
  },
});
