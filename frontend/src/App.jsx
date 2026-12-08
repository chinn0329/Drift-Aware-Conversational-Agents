import { useCallback, useEffect, useState } from "react";
import ChatPanel from "./components/ChatPanel";
import Composer from "./components/Composer";
import DriftSparkline from "./components/DriftSparkline";
import FeaturePanel from "./components/FeaturePanel";
import InterventionLog from "./components/InterventionLog";
import ScoreGauge from "./components/ScoreGauge";
import SignalTimeline from "./components/SignalTimeline";
import StatCards from "./components/StatCards";
import HistoryDiff from "./components/HistoryDiff";

const API = "http://localhost:8000";

export default function App() {
  const [tab, setTab] = useState("conversation");
  const [sid, setSid] = useState(null);
  const [threshold, setThreshold] = useState(0.5);
  const [base, setBase] = useState([]);
  const [drift, setDrift] = useState([]);
  const [busy, setBusy] = useState(false);
  const [scenarios, setScenarios] = useState({});
  const [pick, setPick] = useState("");
  const [progress, setProgress] = useState(null);
  const [error, setError] = useState(null);

  const newSession = useCallback(async () => {
    const d = await fetch(`${API}/session`, { method: "POST" }).then(r => r.json());
    setSid(d.session_id); setThreshold(d.threshold);
    setBase([]); setDrift([]); setProgress(null); setError(null);
    return d.session_id;
  }, []);

  useEffect(() => {
    newSession().catch(e => setError("Cannot reach the server: " + e.message));
    fetch(`${API}/scenarios`).then(r => r.json()).then(s => {
      setScenarios(s); setPick(Object.keys(s)[0] || "");
    }).catch(() => {});
  }, [newSession]);

  async function send(text, id = sid) {
    if (!id || !text.trim()) return false;
    setBusy(true); setError(null);
    try {
      const res = await fetch(`${API}/session/${id}/message`, {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text }) });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const r = await res.json();
      setBase(b => [...b, r.baseline]);
      setDrift(d => [...d, r.drift_aware]);
      return true;
    } catch (e) { setError(e.message); return false; }
    finally { setBusy(false); }
  }

  async function runScenario() {
    const steps = scenarios[pick];
    if (!steps) return;
    const id = await newSession();
    for (let i = 0; i < steps.length; i++) {
      setProgress({ name: pick, done: i, total: steps.length, finished: false });
      if (!(await send(steps[i], id))) return;
    }
    setProgress({ name: pick, done: steps.length, total: steps.length, finished: true });
  }

  function downloadSession() {
    const data = {
      exported_at: new Date().toISOString(),
      session_id: sid,
      threshold,
      scenario: progress?.name ?? null,
      scenario_finished: progress?.finished ?? null,
      baseline: base,
      drift_aware: drift,
    };
    const blob = new Blob([JSON.stringify(data, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `session_${sid ?? "x"}_${pick || "manual"}.json`;
    a.click();
    URL.revokeObjectURL(url);
  }

  const running = progress && !progress.finished;
  const locked = busy || running;
  const last = drift[drift.length - 1];
  const pct = progress ? Math.round(100 * progress.done / progress.total) : 0;
  const nInt = drift.filter(t => t.intervention).length;

  return (
    <>
      <header style={{ display: "flex", justifyContent: "space-between", alignItems: "center",
                       flexWrap: "wrap", gap: 12, marginBottom: 16 }}>
        <div className="brand">
          <div className="logo">🧭</div>
          <div>
            <h1 className="title" style={{ fontSize: 22 }}>Drift-Aware Conversational Agent</h1>
            <div className="muted">Detects the turn where a model commits to a wrong assumption, and intervenes · research prototype</div>
          </div>
        </div>
        <div style={{ display: "flex", gap: 8, flexWrap: "wrap", alignItems: "center" }}>
          <span className="chip">session {sid ?? "…"}</span>
          <span className="chip">threshold {threshold.toFixed(2)}</span>
          <button onClick={downloadSession} disabled={!drift.length}>⬇ Download JSON</button>
        </div>
      </header>

      <nav className="tabs">
        <button className={`tab ${tab === "conversation" ? "active" : ""}`} onClick={() => setTab("conversation")}>
          Conversation
        </button>
        <button className={`tab ${tab === "analysis" ? "active" : ""}`} onClick={() => setTab("analysis")}>
          Results &amp; analysis{nInt > 0 && <span className="count">{nInt}</span>}
        </button>
      </nav>

      {error && <div className="card" style={{ borderColor: "var(--bad)", color: "var(--bad)", marginBottom: 16 }}>
        Error: {error}</div>}

      {tab === "conversation" && (
        <>
          <StatCards turns={drift} threshold={threshold} />

          <div className="card" style={{ marginBottom: 16 }}>
            <div style={{ display: "flex", gap: 8, alignItems: "center", flexWrap: "wrap" }}>
              <b>Scenario</b>
              <select value={pick} onChange={e => setPick(e.target.value)} disabled={locked}>
                {Object.keys(scenarios).map(n => <option key={n} value={n}>{n}</option>)}
              </select>
              <button className="primary" onClick={runScenario} disabled={locked || !pick}>Run scenario</button>
              <button onClick={newSession} disabled={locked}>New session</button>
              <span className="muted" style={{ marginLeft: "auto" }}>
                Both agents receive identical messages. Only the right one is monitored.
              </span>
            </div>
            {progress && (
              <div style={{ marginTop: 12 }}>
                <div style={{ display: "flex", justifyContent: "space-between" }} className="muted">
                  <span>{progress.name}</span>
                  <span>{progress.done}/{progress.total}{progress.finished ? " ✓ done" : " running…"}</span>
                </div>
                <div className="bar" style={{ marginTop: 4 }}>
                  <div style={{ width: `${pct}%`, background: "var(--accent)", transition: "width .4s" }} />
                </div>
              </div>
            )}
          </div>

          <div className="grid">
            <ChatPanel title="Vanilla baseline" subtitle="No monitoring" turns={base} busy={locked} />
            <ChatPanel title="Drift-aware agent" subtitle="Scored each turn · intervenes above threshold"
                       turns={drift} busy={locked} showBadges />
          </div>

          <Composer onSend={send} busy={locked} />
        </>
      )}

      {tab === "analysis" && (
        drift.length === 0 ? (
          <div className="card muted">No data yet. Run a scenario or send a message in the Conversation tab.</div>
        ) : (
          <>
            <div className="two-col">
              <div style={{ display: "flex", flexDirection: "column", gap: 16 }}>
                <DriftSparkline turns={drift} threshold={threshold} />
                <SignalTimeline turns={drift} />
                <FeaturePanel turn={last} />
              </div>
              <div style={{ display: "flex", flexDirection: "column", gap: 16 }}>
                <ScoreGauge turns={drift} threshold={threshold} />
                <InterventionLog turns={drift} />
              </div>
            </div>

            <HistoryDiff turns={drift} />
          </>
        )
      )}

      <footer className="muted" style={{ marginTop: 16 }}>
        The detector is a research model with modest accuracy. A flag means "this conversation
        looks risky", not "the answer is wrong".
      </footer>
    </>
  );
}