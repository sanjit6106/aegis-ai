export const base = "/api/v1";
export async function api(path, body) {
  const response = await fetch(
    base + path,
    body === undefined
      ? {}
      : {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(body),
        },
  );
  if (!response.ok) {
    const message = (await response.json().catch(() => ({}))).detail;
    throw Error(
      typeof message === "string"
        ? message
        : "Request failed (" + response.status + ")",
    );
  }
  return response.headers.get("content-type")?.includes("json")
    ? response.json()
    : response.text();
}
export const initialRun = (runs) =>
  (
    runs.find((r) => r.status === "running") ??
    runs.find((r) => r.status === "completed") ??
    runs[0]
  )?.run_id;
export function append(stream, row) {
  if (stream.rows.at(-1)?.time_step >= row.time_step) return stream;
  return {
    rows: [...stream.rows.slice(-499), row],
    count: stream.count + 1,
    anomalies: stream.anomalies + Number(row.is_anomaly),
  };
}
export function percentile(rows) {
  const values = rows
    .map((r) => r.inference_latency_ms)
    .filter(Number.isFinite)
    .sort((a, b) => a - b);
  if (!values.length) return null;
  const i = (values.length - 1) * 0.95;
  return (
    values[Math.floor(i)] +
    (values[Math.ceil(i)] - values[Math.floor(i)]) * (i % 1)
  );
}
export const pretty = (v) => v?.replaceAll("_", " ") || "—";
export const format = (n, digits = 2) =>
  Number.isFinite(n) ? n.toFixed(digits) : "—";
