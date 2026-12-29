import React, { useState } from "react";
import { format } from "./data.js";

export function Chart({ rows }) {
  const [index, hover] = useState(null),
    [size, range] = useState(500);
  const points = rows.slice(-size),
    last = points.at(-1);
  const x = (i) => (points.length === 1 ? 50 : (100 * i) / (points.length - 1));
  const y = (r) => 100 * (1 - r.anomaly_score);
  const line = points.map((r, i) => x(i) + "," + y(r)).join(" ");
  const selected = points[index];
  return (
    <section className="panel chart">
      <header>
        <h2>Anomaly score</h2>
        <select
          aria-label="Chart window"
          value={size}
          onChange={(e) => range(+e.target.value)}
        >
          {[50, 100, 500].map((n) => (
            <option key={n} value={n}>
              Last {n} steps
            </option>
          ))}
        </select>
      </header>
      <div className="legend">
        <span>
          <b />
          Ensemble
        </span>
        <span>
          <b className="dashed" />
          Threshold {last?.anomaly_threshold}
        </span>
        <span>
          <b className="dot" />
          Anomaly
        </span>
      </div>
      {!last ? (
        <p className="empty">Waiting for observations</p>
      ) : (
        <div
          className="plot"
          onPointerLeave={() => hover(null)}
          onPointerMove={(e) => {
            const box = e.currentTarget.getBoundingClientRect();
            hover(
              Math.round(
                ((e.clientX - box.left) / box.width) * (points.length - 1),
              ),
            );
          }}
        >
          {[0, 0.25, 0.5, 0.75, 1].map((t) => (
            <div className="gridline" key={t} style={{ bottom: t * 100 + "%" }}>
              <small>{t.toFixed(2)}</small>
            </div>
          ))}
          <svg
            viewBox="0 0 100 100"
            preserveAspectRatio="none"
            role="img"
            aria-label={
              "Anomaly scores from step " +
              points[0].time_step +
              " to " +
              last.time_step
            }
          >
            <defs>
              <linearGradient id="area" x1="0" y1="0" x2="0" y2="1">
                <stop stopColor="#13b6a6" stopOpacity=".26" />
                <stop offset="1" stopColor="#13b6a6" stopOpacity=".01" />
              </linearGradient>
            </defs>
            <polygon points={"0,100 " + line + " 100,100"} fill="url(#area)" />
            <polyline
              fill="none"
              vectorEffect="non-scaling-stroke"
              stroke="#008d83"
              strokeWidth="2.2"
              points={line}
            />
          </svg>
          <div
            className="threshold"
            style={{ bottom: 100 * last.anomaly_threshold + "%" }}
          />
          {points.map(
            (r, i) =>
              (r.is_anomaly || points.length === 1) && (
                <i
                  key={r.time_step}
                  className={r.is_anomaly ? "alert" : ""}
                  style={{ left: x(i) + "%", top: y(r) + "%" }}
                />
              ),
          )}
          {Array.from(
            new Set(
              [0, 0.25, 0.5, 0.75, 1].map((n) =>
                Math.round(n * (points.length - 1)),
              ),
            ),
          ).map((i) => (
            <small className="tick" key={i} style={{ left: x(i) + "%" }}>
              {points[i].time_step}
            </small>
          ))}
          {selected && (
            <div className="cross" style={{ left: x(index) + "%" }}>
              <span style={x(index) > 60 ? { right: 5 } : { left: 5 }}>
                Step {selected.time_step} · {format(selected.anomaly_score, 4)}
              </span>
            </div>
          )}
        </div>
      )}
    </section>
  );
}
