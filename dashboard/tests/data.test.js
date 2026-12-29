import test from "node:test";
import assert from "node:assert/strict";
import { initialRun, append, percentile } from "../src/data.js";

test("prefer active then completed runs", () => {
  const records = ["interrupted", "completed", "running"].map((status) => ({
    status,
    run_id: status,
  }));
  assert.equal(initialRun(records), "running");
  assert.equal(initialRun(records.slice(0, 2)), "completed");
  assert.equal(initialRun([]), undefined);
});
test("bound memory and ignore repeated steps", () => {
  let s = { rows: [], count: 0, anomalies: 0 };
  for (let i = 0; i < 510; i++)
    s = append(s, { time_step: i, is_anomaly: i === 1 });
  assert.equal(s.rows.length, 500);
  assert.equal(s.count, 510);
  assert.equal(s.anomalies, 1);
  assert.equal(append(s, { time_step: 509 }), s);
});
test("latency uses interpolated p95", () => {
  assert.equal(percentile([]), null);
  assert.equal(
    percentile(
      [0, 10].map((inference_latency_ms) => ({ inference_latency_ms })),
    ),
    9.5,
  );
});
