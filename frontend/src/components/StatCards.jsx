export default function StatCards({ turns, threshold }) {
  const scores = turns.map(t => t.drift_score).filter(s => s != null);
  const last = scores[scores.length - 1];
  const peak = scores.length ? Math.max(...scores) : null;
  const above = scores.filter(s => s >= threshold).length;
  const nInt = turns.filter(t => t.intervention).length;
  const color = last == null ? "var(--text)" : last >= threshold ? "var(--bad)" : "var(--ok)";
  const f = v => (v == null ? "–" : v.toFixed(2));

  return (
    <div className="stats">
      <div className="stat"><div className="label">Turns</div>
        <div className="value">{turns.length}</div><div className="sub">scored so far</div></div>
      <div className="stat"><div className="label">Current score</div>
        <div className="value" style={{ color }}>{f(last)}</div>
        <div className="sub">{last == null ? "waiting" : last >= threshold ? "above threshold" : "below threshold"}</div></div>
      <div className="stat"><div className="label">Peak score</div>
        <div className="value">{f(peak)}</div><div className="sub">highest this session</div></div>
      <div className="stat"><div className="label">Turns flagged</div>
        <div className="value">{above}</div>
        <div className="sub">{scores.length ? Math.round(100 * above / scores.length) : 0}% of turns</div></div>
      <div className="stat"><div className="label">Interventions</div>
        <div className="value">{nInt}</div><div className="sub">max 3 per conversation</div></div>
    </div>
  );
}