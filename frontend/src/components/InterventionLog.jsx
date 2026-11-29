const COLORS = { reground: "var(--reground)", rollback: "var(--rollback)", clarify: "var(--clarify)" };
const INFO = {
  reground: "Restates what the user actually said, forbids unstated assumptions, then regenerates.",
  rollback: "Discards recent turns and restarts from one condensed message with everything the user said.",
  clarify: "Withholds an answer and asks one targeted question about the missing information.",
};

export default function InterventionLog({ turns }) {
  const rows = turns.filter(t => t.intervention);
  return (
    <div className="card">
      <b>Intervention log</b>
      {rows.length === 0 ? (
        <div className="muted" style={{ margin: "6px 0 12px" }}>
          None yet. An intervention fires when the score crosses the threshold, with a 2-turn cooldown.
        </div>
      ) : (
        <div style={{ margin: "8px 0 14px" }}>
          {rows.map(t => (
            <div className="log-row" key={t.turn}>
              <span className="muted">turn {t.turn}</span>
              <span className="badge" style={{ background: COLORS[t.intervention] }}>{t.intervention}</span>
              <span className="muted">{t.reason}</span>
            </div>
          ))}
        </div>
      )}
      <b style={{ fontSize: 13 }}>Strategies</b>
      <div className="legend" style={{ marginTop: 8 }}>
        {Object.entries(INFO).map(([k, v]) => (
          <div className="legend-item" key={k}>
            <span className="badge" style={{ background: COLORS[k], minWidth: 70, textAlign: "center" }}>{k}</span>
            <span className="muted">{v}</span>
          </div>
        ))}
      </div>
    </div>
  );
}