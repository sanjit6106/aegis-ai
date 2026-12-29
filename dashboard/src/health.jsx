import React from "react";
import { ShieldCheck, AlertTriangle } from "lucide-react";
import { useResource } from "./hooks.js";
import { format, pretty } from "./data.js";

export function Health({ run }) {
  const inventory = useResource("/models/releases", 60000);
  const stats = useResource(run && "/replays/" + run + "/monitoring", 5000);
  const data = inventory.data,
    m = stats.data;
  const r = data?.machines.find((x) => x.machine === m?.machine);
  return (
    <>
      <section className="panel">
        <header>
          <h2>Replay monitoring</h2>
          <span className="badge">{run || "No run"}</span>
        </header>
        {stats.error && <p role="alert">{stats.error}</p>}
        {m && (
          <>
            <p>
              {m.machine} · {m.samples} valid samples ·{" "}
              {m.release_id
                ? r?.release_id === m.release_id
                  ? "Matches current release"
                  : "Release differs or is unavailable"
                : "Historical run · release unverified"}
            </p>
            <div className="stats">
              {[
                ["Score shift (KS)", format(m.ks_distance, 3)],
                [
                  "Anomaly rate",
                  m.anomaly_rate == null
                    ? "—"
                    : format(m.anomaly_rate * 100) + "%",
                ],
                ["P95 latency", format(m.p95_latency_ms) + " ms"],
                ["Invalid rows / gaps", m.invalid_rows + " / " + m.step_gaps],
              ].map(([label, value]) => (
                <div className="stat" key={label}>
                  <small>{label}</small>
                  <strong>{value}</strong>
                </div>
              ))}
            </div>
            {m.signals.map((s) => (
              <span key={s} className="badge amber">
                {pretty(s)}{" "}
              </span>
            ))}
            <p>
              Score shift compares the first and latest {m.window} observations.
              Requires {2 * m.window} consecutive valid samples. Review at KS ≥{" "}
              {m.shift_limit} or P95 above {m.latency_limit_ms} ms. These
              signals do not measure accuracy.
            </p>
          </>
        )}
      </section>
      {inventory.error && <p role="alert">{inventory.error}</p>}
      {!data && !inventory.error && <p>Verifying model artifacts…</p>}
      {data && (
        <>
          <section className="panel list">
            <header>
              <h2>
                {data.recorded_demo
                  ? "Recorded demo · no model weights"
                  : "Model releases"}
              </h2>
              <span className="badge">{data.registered.length} registered</span>
            </header>
            <div className="scroll">
              <table>
                <thead>
                  <tr>
                    <th>Machine</th>
                    <th>Version</th>
                    <th>Release ID</th>
                    <th>Artifacts</th>
                    <th>Integrity</th>
                  </tr>
                </thead>
                <tbody>
                  {data.machines.map((x) => (
                    <tr key={x.machine}>
                      <td>{x.machine}</td>
                      <td>{x.identity?.model_version || "—"}</td>
                      <td title={x.release_id}>
                        {x.release_id?.slice(0, 12) || "—"}
                      </td>
                      <td>{Object.keys(x.identity?.artifacts || {}).length}</td>
                      <td>
                        {x.verified ? (
                          <span className="good">
                            <ShieldCheck size={15} /> Verified
                          </span>
                        ) : (
                          <span className="badge open">Failed</span>
                        )}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>
          <details className="panel">
            <summary>Registered release history</summary>
            {data.registered.length === 0 && <p>No recorded releases yet.</p>}
            {data.registered.map((x) => (
              <details key={x.release_id}>
                <summary>
                  {x.identity.machine} · {x.release_id.slice(0, 12)} ·{" "}
                  {new Date(x.registered_at).toLocaleString()}
                </summary>
                <pre>{JSON.stringify(x, null, 2)}</pre>
              </details>
            ))}
          </details>
          <section className="panel list">
            <header>
              <h2>Held-out evaluation</h2>
              <span className="badge amber">
                {data.acceptance.criteria_passed} of{" "}
                {data.acceptance.criteria_total} passed
              </span>
            </header>
            <div className="scroll">
              <table>
                <thead>
                  <tr>
                    <th>Metric</th>
                    <th>Actual</th>
                    <th>Target</th>
                    <th>Result</th>
                  </tr>
                </thead>
                <tbody>
                  {Object.entries(data.acceptance.checks).map(([name, row]) => (
                    <tr key={name}>
                      <td>{pretty(name)}</td>
                      <td>{format(row.actual, 4)}</td>
                      <td>
                        {row.operator} {row.target}
                      </td>
                      <td className={row.passed ? "good" : "warn"}>
                        {row.passed ? "Passed" : "Failed"}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>
          <p>
            <AlertTriangle size={15} /> Early prediction and deployment
            disabled. Human review required.
          </p>
        </>
      )}
    </>
  );
}
