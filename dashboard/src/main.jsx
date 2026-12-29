import React, { useState, useRef, useEffect } from "react";
import { createRoot } from "react-dom/client";
import {
  Activity,
  LayoutDashboard,
  ShieldCheck,
  FileSearch,
  TriangleAlert,
  Boxes,
  Play,
  Square,
  X,
  ChevronRight,
  ArrowRight,
  Radio,
  Timer,
  Layers,
  LockKeyhole,
  History,
} from "lucide-react";
import "@fontsource-variable/inter";
import "./style.css";
import { api, format, initialRun, percentile, pretty } from "./data.js";
import { useResource, useStream } from "./hooks.js";
import { Health } from "./health.jsx";
import { Chart } from "./chart.jsx";

const pages = {
  Overview: LayoutDashboard,
  Incidents: TriangleAlert,
  Investigations: FileSearch,
  Replays: History,
  "Model health": Boxes,
};
const labels = {
  isolation_forest: "Isolation Forest",
  autoencoder: "Autoencoder",
  lstm: "LSTM",
};
function Modal({ title, close, children }) {
  const ref = useRef();
  useEffect(() => {
    ref.current.showModal();
  }, []);
  return (
    <dialog ref={ref} onCancel={close}>
      <header>
        <h2>{title}</h2>
        <button aria-label="Close" onClick={close}>
          <X size={18} />
        </button>
      </header>
      {children}
    </dialog>
  );
}
function Replay({ machines, close, started }) {
  const [error, set] = useState(""),
    [busy, wait] = useState(false);
  async function submit(e) {
    e.preventDefault();
    wait(true);
    const body = Object.fromEntries(new FormData(e.currentTarget));
    for (const key of Object.keys(body))
      if (key !== "machine") body[key] = Number(body[key]);
    try {
      started((await api("/replays", body)).run_id);
    } catch (err) {
      set(err.message);
      wait(false);
    }
  }
  return (
    <Modal title="New replay" close={close}>
      <form onSubmit={submit}>
        <label>
          Machine
          <select name="machine" required>
            {machines.map((m) => (
              <option key={m}>{m}</option>
            ))}
          </select>
        </label>
        <div className="pairs">
          {[
            ["start", "Start step", 2100, 0, 1000000],
            ["limit", "Observations", 200, 1, 50000],
            ["interval", "Interval (seconds)", 0.1, 0, 10],
            ["max_investigations", "Max investigations", 0, 0, 5],
          ].map(([name, title, value, min, max]) => (
            <label key={name}>
              {title}
              <input
                type="number"
                required
                {...{ name, min, max }}
                step={name === "interval" ? 0.01 : 1}
                defaultValue={value}
              />
            </label>
          ))}
        </div>
        <p>
          Uses recorded SMD telemetry. Investigations above zero require local
          Ollama. Automatic remediation is disabled.
        </p>
        {error && <p role="alert">{error}</p>}
        <button className="primary" disabled={busy || !machines.length}>
          Start replay
        </button>
      </form>
    </Modal>
  );
}
function Incident({ item, run, close, refresh }) {
  const [error, set] = useState("");
  async function ack(e) {
    e.preventDefault();
    try {
      await api(
        "/incidents/" + item.incident_id + "/acknowledge?run_id=" + run,
        { operator: e.target.operator.value },
      );
      refresh();
      close();
    } catch (err) {
      set(err.message);
    }
  }
  return (
    <Modal title={item.incident_id} close={close}>
      <p>
        {item.machine} · {pretty(item.trigger)} · {item.status}
      </p>
      <p>
        Opened at step {item.opened_step} · Peak score{" "}
        {format(item.maximum_anomaly_score, 4)}
      </p>
      {item.acknowledgement ? (
        <p>Acknowledged by {item.acknowledgement.operator}</p>
      ) : (
        <form onSubmit={ack}>
          <label>
            Operator name
            <input name="operator" required maxLength={80} />
          </label>
          <p>
            Acknowledgement records receipt only. It cannot close the incident
            or authorize changes.
          </p>
          {error && <p role="alert">{error}</p>}
          <button className="primary">Acknowledge incident</button>
        </form>
      )}
    </Modal>
  );
}
function Report({ item, close }) {
  const path = "/investigations/" + item.incident_id;
  const archived = item.validated === false;
  const report = useResource(
    archived
      ? "/replays/" + item.run_id + "/archived-reports/" + item.incident_id
      : path + "/report",
  );
  const details = useResource(!archived && path);
  const audit = useResource(!archived && path + "/events");
  return (
    <Modal title={item.incident_id} close={close}>
      <p>
        {archived ? "Historical report · Unvalidated" : pretty(item.status)} ·
        Human review required
      </p>
      <pre>{report.data || report.error || "Loading report…"}</pre>
      {details.data?.evidence && (
        <details>
          <summary>Diagnostic evidence</summary>
          <pre>{JSON.stringify(details.data.evidence, null, 2)}</pre>
        </details>
      )}
      {audit.data && (
        <details>
          <summary>Audit history</summary>
          {audit.data.map((e) => (
            <p key={e.event_id}>
              {pretty(e.event_type)} · {e.created_at}
            </p>
          ))}
        </details>
      )}
    </Modal>
  );
}
function List({ title, items, columns, render, select, action }) {
  return (
    <section className="panel list">
      <header>
        <h2>{title}</h2>
        {action}
      </header>
      {!items.length ? (
        <p className="empty">No {title.toLowerCase()} for this selection.</p>
      ) : (
        <div className="scroll">
          <table>
            <thead>
              <tr>
                {columns.map((k) => (
                  <th key={k}>{k}</th>
                ))}
                <th />
              </tr>
            </thead>
            <tbody>
              {items.map((item) => (
                <tr
                  key={item.incident_id || item.run_id}
                  onClick={() => select(item)}
                >
                  {render(item).map((v, i) => (
                    <td key={i}>
                      {i === 0 ? <button className="link">{v}</button> : v}
                    </td>
                  ))}
                  <td>
                    <ChevronRight size={16} />
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </section>
  );
}
function Stat({ title, value, icon: Icon, caption }) {
  return (
    <div className="panel stat">
      <span>
        <Icon size={17} />
        {title}
      </span>
      <strong>{value}</strong>
      <small>{caption}</small>
    </div>
  );
}
function App() {
  const [page, go] = useState("Overview"),
    [chosen, choose] = useState(""),
    [modal, show] = useState(null);
  const [revision, bump] = useState(0),
    [error, setError] = useState(""),
    [filter, filterBy] = useState("");
  const refresh = () => bump((v) => v + 1);
  const history = useResource("/replays?limit=200", 4000, revision);
  const runs = history.data || [];
  const active = runs.find((r) => ["running", "stopping"].includes(r.status));
  const run = chosen || initialRun(runs);
  const selected = runs.find((r) => r.run_id === run);
  const summary = selected?.summary;
  const model = useResource("/model", 30000),
    host = useResource(
      model.data && !model.data.recorded_demo && "/telemetry/host",
      5000,
    );
  const status = useResource("/status", 5000);
  const stream = useStream(run);
  const incidentData = useResource(
    run && "/incidents?limit=200&run_id=" + run,
    5000,
    revision,
  );
  const investigations = useResource(
    run && "/investigations?limit=200&run_id=" + run,
    5000,
    revision,
  );
  const archives = useResource(
    run && "/replays/" + run + "/archived-reports",
    0,
    revision,
  );
  const incidents = incidentData.data || [],
    last = stream.rows.at(-1);
  const jobs = [...(investigations.data || []), ...(archives.data || [])];
  const machine =
    summary?.machine || selected?.request?.machine || last?.machine;
  function openRun(id) {
    setError("");
    choose(id);
    go("Overview");
    show(null);
    filterBy("");
    refresh();
  }
  async function stop() {
    try {
      await api("/replays/" + active.run_id + "/stop", {});
      refresh();
    } catch (err) {
      setError(err.message);
    }
  }
  const issue =
    error ||
    history.error ||
    model.error ||
    status.error ||
    incidentData.error ||
    investigations.error ||
    archives.error;
  return (
    <div className="shell">
      <aside>
        <div className="brand">
          <ShieldCheck size={31} />
          Aegis <em>AI</em>
        </div>
        <small>WORKSPACE</small>
        <nav>
          {Object.entries(pages).map(([label, Icon]) => (
            <button
              key={label}
              className={page === label ? "selected" : ""}
              onClick={() => go(label)}
            >
              <Icon size={18} />
              {label}
            </button>
          ))}
        </nav>
        <div className="foot">
          <LockKeyhole size={18} />
          <strong>Human review</strong>
          <p>Automatic remediation disabled</p>
        </div>
        <div className="local">
          <b className={status.data ? "online" : ""} />
          {status.data ? "API connected" : "API unavailable"}
        </div>
      </aside>
      <main>
        <div className="top">
          <div>
            <h1>{page}</h1>
            <span className="badge amber">Experimental</span>
          </div>
          <div>
            {run && (
              <select
                aria-label="Replay"
                value={run}
                onChange={(e) => openRun(e.target.value)}
              >
                {runs.map((r) => (
                  <option key={r.run_id} value={r.run_id}>
                    Run {r.run_id}
                  </option>
                ))}
              </select>
            )}
            {model.data?.recorded_demo ? (
              <span className="badge">Recorded demo</span>
            ) : active ? (
              <button
                className="stop"
                disabled={active.status === "stopping"}
                onClick={stop}
              >
                <Square size={14} />
                Stop {active.run_id}
              </button>
            ) : (
              <button
                className="primary"
                disabled={!model.data}
                onClick={() => show({ type: "new" })}
              >
                <Play size={15} />
                New replay
              </button>
            )}
          </div>
        </div>
        {issue && (
          <p role="alert">
            {issue}{" "}
            <button
              onClick={() => {
                refresh();
                setError("");
              }}
            >
              Retry
            </button>
          </p>
        )}
        {page !== "Model health" && (
          <div className="context">
            <Radio size={16} />
            {machine || "SMD replay"} <span> / </span>{" "}
            {stream.reconnecting ? "Reconnecting" : pretty(selected?.status)}{" "}
            <span> / </span> {run || "Select a run"}
          </div>
        )}
        {page === "Overview" && (
          <>
            <div className="stats">
              <Stat
                icon={Activity}
                title="Observations"
                value={(
                  summary?.observations_processed ?? stream.count
                ).toLocaleString()}
                caption="SMD telemetry"
              />
              <Stat
                icon={TriangleAlert}
                title="Anomalies"
                value={summary?.anomalous_observations ?? stream.anomalies}
                caption="Flagged observations"
              />
              <Stat
                icon={Layers}
                title="Incidents"
                value={summary?.incidents_created ?? incidents.length}
                caption={
                  incidents.filter((r) => r.status === "open").length + " open"
                }
              />
              <Stat
                icon={Timer}
                title="P95 latency"
                value={
                  format(
                    summary?.p95_inference_latency_ms ??
                      percentile(stream.rows),
                  ) + " ms"
                }
                caption={summary ? "Replay inference" : "Recent inference"}
              />
            </div>
            <div className="visual">
              <Chart key={run} rows={stream.rows} />
              <section className="panel detectors">
                <header>
                  <h2>Detector scores</h2>
                </header>
                <small>Latest step · {last?.time_step ?? "—"}</small>
                {Object.entries(labels).map(([key, name]) => (
                  <div className="meter" key={key}>
                    <div>
                      {name}
                      <strong>{format(last?.detector_scores?.[key], 3)}</strong>
                    </div>
                    <div>
                      <div
                        style={{
                          width:
                            (last?.detector_scores?.[key] || 0) * 100 + "%",
                        }}
                      />
                    </div>
                  </div>
                ))}
                <div className="total">
                  Ensemble score
                  <strong>{format(last?.anomaly_score, 3)}</strong>
                </div>
              </section>
            </div>
          </>
        )}
        {page === "Incidents" && (
          <select
            aria-label="Incident status"
            value={filter}
            onChange={(e) => filterBy(e.target.value)}
          >
            <option value="">All states</option>
            <option value="open">Open</option>
            <option value="closed">Closed</option>
          </select>
        )}
        {["Incidents", "Overview"].includes(page) && (
          <List
            title={page === "Overview" ? "Recent incidents" : "Incidents"}
            items={
              page === "Overview"
                ? incidents.slice(0, 5)
                : incidents.filter((r) => !filter || r.status === filter)
            }
            columns={[
              "Incident",
              "State",
              "Opened at",
              "Peak score",
              "Acknowledged",
            ]}
            render={(i) => [
              i.incident_id,
              <span className={"badge " + i.status}>{i.status}</span>,
              "Step " + i.opened_step,
              format(i.maximum_anomaly_score, 4),
              i.acknowledgement?.operator || "—",
            ]}
            select={(item) => show({ type: "incident", item })}
            action={
              page === "Overview" && (
                <button
                  className="link"
                  onClick={() => {
                    filterBy("");
                    go("Incidents");
                  }}
                >
                  View all <ArrowRight size={14} />
                </button>
              )
            }
          />
        )}
        {page === "Overview" && !model.data?.recorded_demo && (
          <div className="host">
            Local host ·{" "}
            {host.data
              ? "CPU " +
                host.data.metrics.cpu_percent +
                "%  /  Memory " +
                host.data.metrics.memory_percent +
                "%  /  Disk " +
                host.data.metrics.disk_percent +
                "%"
              : "Metrics unavailable"}{" "}
            · Excluded from inference
          </div>
        )}
        {page === "Investigations" && (
          <List
            title="Investigations"
            items={jobs}
            columns={["Incident", "Status", "Attempts", "Last update"]}
            render={(i) => [
              i.incident_id,
              i.validated === false
                ? "Archived · unvalidated"
                : pretty(i.status),
              i.attempts ?? "—",
              i.updated_at ? new Date(i.updated_at).toLocaleString() : "—",
            ]}
            select={(item) => show({ type: "report", item })}
          />
        )}
        {page === "Replays" && (
          <List
            title="Replays"
            items={runs}
            columns={["Run", "Machine", "Status", "Observations", "Incidents"]}
            render={(i) => [
              i.run_id,
              i.summary?.machine || i.request?.machine || "—",
              pretty(i.status),
              i.summary?.observations_processed ?? "—",
              i.summary?.incidents_created ?? "—",
            ]}
            select={(i) => openRun(i.run_id)}
          />
        )}
        {page === "Model health" && <Health run={run} />}
      </main>
      {modal?.type === "new" && (
        <Replay
          machines={model.data?.supported_machines || []}
          close={() => show(null)}
          started={openRun}
        />
      )}
      {modal?.type === "incident" && (
        <Incident
          item={modal.item}
          run={run}
          close={() => show(null)}
          refresh={refresh}
        />
      )}
      {modal?.type === "report" && (
        <Report item={modal.item} close={() => show(null)} />
      )}
    </div>
  );
}
createRoot(document.getElementById("root")).render(<App />);
