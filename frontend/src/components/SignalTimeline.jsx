const SERIES = [
  ["self_consistency_variance", "Self-consistency", "#4f8cff"],
  ["contradiction_score", "Contradiction", "#ef4444"],
  ["confidence", "Confidence", "#34d399"],
  ["silent_commitment_ratio", "Silent commitment", "#f59e0b"],
];

export default function SignalTimeline({ turns }) {
  const W = 560, H = 150, L = 30, R = 10, T = 10, B = 22;
  const rows = turns.filter(t => t.features);
  if (!rows.length) return null;
  const n = Math.max(rows.length, 2);
  const x = i => L + (i / (n - 1)) * (W - L - R);
  const y = v => T + (1 - Math.min(1, Math.max(0, v))) * (H - T - B);
  return (
    <div className="card">
      <b>Raw signals by turn</b>
      <div style={{ display: "flex", gap: 12, flexWrap: "wrap", margin: "6px 0" }}>
        {SERIES.map(([, label, c]) => (
          <span key={label} className="muted"><span style={{ color: c }}>●</span> {label}</span>
        ))}
      </div>
      <svg viewBox={`0 0 ${W} ${H}`} style={{ width: "100%" }}>
        {[0, 0.5, 1].map(v => (
          <g key={v}>
            <line x1={L} x2={W - R} y1={y(v)} y2={y(v)} stroke="#263247" />
            <text x={L - 6} y={y(v) + 3} fill="#8b97ad" fontSize="9" textAnchor="end">{v}</text>
          </g>
        ))}
        {SERIES.map(([key, label, c]) => (
          <polyline key={key} fill="none" stroke={c} strokeWidth="2"
            points={rows.map((t, i) => `${x(i)},${y(t.features[key] ?? 0)}`).join(" ")} />
        ))}
        {rows.map((t, i) => (
          <text key={t.turn} x={x(i)} y={H - 6} fill="#8b97ad" fontSize="9" textAnchor="middle">{t.turn}</text>
        ))}
      </svg>
    </div>
  );
}