import { defineConfig } from "@playwright/test";
export default defineConfig({
  testMatch: "**/*.spec.js",
  workers: 1,
  use: { baseURL: "http://127.0.0.1:18761", channel: "chrome" },
  webServer: {
    command: "cd .. && .venv/bin/python dashboard/tests/server.py",
    url: "http://127.0.0.1:18761/health/live",
  },
});
