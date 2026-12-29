import { useState, useEffect } from "react";
import { api, append } from "./data.js";

export function useResource(path, interval = 0, refresh = 0) {
  const [state, set] = useState({});
  useEffect(() => {
    if (!path) return;
    let disposed = false,
      timer;
    async function load() {
      try {
        const data = await api(path);
        if (!disposed) set({ path, data });
      } catch (e) {
        if (!disposed) set({ path, error: e.message });
      }
      if (interval && !disposed) timer = setTimeout(load, interval);
    }
    load();
    return () => {
      disposed = true;
      clearTimeout(timer);
    };
  }, [path, interval, refresh]);
  return state.path === path ? state : {};
}

const empty = { rows: [], count: 0, anomalies: 0 };
export function useStream(run) {
  const [state, set] = useState(empty);
  useEffect(() => {
    if (!run) return;
    let socket,
      timer,
      disposed = false,
      done = false,
      stream = empty;
    function connect() {
      const after = stream.rows.at(-1)?.time_step ?? -1;
      const protocol = location.protocol === "https:" ? "wss:" : "ws:";
      socket = new WebSocket(
        protocol +
          "//" +
          location.host +
          "/api/v1/ws/telemetry/" +
          run +
          "?after_step=" +
          after,
      );
      socket.onmessage = (e) => {
        if (disposed) return;
        const msg = JSON.parse(e.data);
        if (msg.type === "telemetry") stream = append(stream, msg.data);
        else if (msg.type === "end") done = true;
        set({ ...stream, run, ended: done });
      };
      socket.onclose = () => {
        if (!disposed && !done) {
          set({ ...stream, run, reconnecting: true });
          timer = setTimeout(connect, 2500);
        }
      };
    }
    connect();
    return () => {
      disposed = true;
      clearTimeout(timer);
      socket.close();
    };
  }, [run]);
  return state.run === run ? state : empty;
}
