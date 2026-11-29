const LABELS = {
  self_consistency: "Self-consistency",
  contradiction: "Contradiction",
  confidence: "Confidence",
  silent_commitment: "Silent commitment",
};

export default function FeaturePanel({ turn }) {
  if (!turn?.features) return null;
  const c = turn.contributions || {};
  const max = Math.max(...Object.values(c), 1e-9);
  return (
    <div className="card">
      <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 8 }}>
        <b>Why this score?</b>
        <span className="chip">dominant: {turn.dominant_signal ? LABELS[turn.dominant_signal] : "none"}</span>
      </div>
      {Object.entries(c).map(([k, v]) => (
        <div key={k} style={{ marginBottom: 8 }}>
          <div style={{ display: "flex", justifyContent: "space-between" }}>
            <span>{LABELS[k] ?? k}</span><span className="muted">{v.toFixed(3)}</span>
          </div>
          <div className="bar">
            <div style={{ width: `${Math.max(0, v) / max * 100}%`,
                          background: k === turn.dominant_signal ? "var(--bad)" : "var(--accent)" }} />
          </div>
        </div>
      ))}
      <details style={{ marginTop: 8 }}>
        <summary className="muted">Raw features (turn {turn.turn})</summary>
        <table style={{ width: "100%", marginTop: 6, fontSize: 12 }}>
          <tbody>
            {Object.entries(turn.features).map(([k, v]) => (
              <tr key={k}><td className="muted">{k}</td><td style={{ textAlign: "right" }}>{Number(v).toFixed(3)}</td></tr>
            ))}
          </tbody>
        </table>
      </details>
      <div className="muted" style={{ marginTop: 6 }}>
        Bars show how much the score drops if that signal were replaced by a healthy value.
      </div>
    </div>
  );
}