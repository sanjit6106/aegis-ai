import { defineConfig } from "@playwright/test";
export default defineConfig({
  testMatch: "**/recording.demo.js",
  workers: 1,
  use: {
    baseURL: "http://127.0.0.1:8000",
    channel: "chrome",
    viewport: { width: 1440, height: 960 },
  },
  webServer: {
    command: "cd .. && .venv/bin/python -m src.demo",
    url: "http://127.0.0.1:8000/health/live",
  },
});
