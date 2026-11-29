export default function ScoreGauge({ turns, threshold }) {
  const scores = turns.map(t => t.drift_score).filter(s => s != null);
  const v = scores.length ? scores[scores.length - 1] : 0;
  const pt = (val, r) => {
    const a = Math.PI * (1 - val);
    return [100 + r * Math.cos(a), 100 - r * Math.sin(a)];
  };
  const [x1, y1] = pt(threshold, 68), [x2, y2] = pt(threshold, 92);
  const color = !scores.length ? "#8b97ad" : v >= threshold ? "#ef4444" : "#34d399";
  return (
    <div className="card" style={{ textAlign: "center" }}>
      <b>Current drift score</b>
      <svg viewBox="0 0 200 120" style={{ width: "100%", maxWidth: 260, display: "block", margin: "6px auto 0" }}>
        <path d="M20 100 A80 80 0 0 1 180 100" fill="none" stroke="#263247" strokeWidth="14"
              strokeLinecap="round" pathLength="100" />
        <path d="M20 100 A80 80 0 0 1 180 100" fill="none" stroke={color} strokeWidth="14"
              strokeLinecap="round" pathLength="100" strokeDasharray={`${v * 100} 100`}
              style={{ transition: "stroke-dasharray .6s, stroke .3s" }} />
        <line x1={x1} y1={y1} x2={x2} y2={y2} stroke="#f59e0b" strokeWidth="2" />
        <text x="100" y="92" textAnchor="middle" fill={color} fontSize="30" fontWeight="650">
          {scores.length ? v.toFixed(2) : "–"}</text>
      </svg>
      <div className="muted">orange tick = threshold {threshold.toFixed(2)}</div>
    </div>
  );
}