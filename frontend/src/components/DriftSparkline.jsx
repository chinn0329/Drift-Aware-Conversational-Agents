export default function DriftSparkline({ turns, threshold }) {
  const W = 560, H = 160, L = 34, R = 12, T = 12, B = 24;
  const n = Math.max(turns.length, 2);
  const x = i => L + (i / (n - 1)) * (W - L - R);
  const y = v => T + (1 - Math.min(1, Math.max(0, v))) * (H - T - B);
  const pts = turns.map((t, i) => `${x(i)},${y(t.drift_score ?? 0)}`).join(" ");

  return (
    <div className="card">
      <div style={{ display: "flex", justifyContent: "space-between" }}>
        <b>Drift score by turn</b>
        <span className="muted">dots: ● below threshold ● above · ◆ intervention</span>
      </div>
      <svg viewBox={`0 0 ${W} ${H}`} style={{ width: "100%", marginTop: 6 }}>
        {[0, 0.25, 0.5, 0.75, 1].map(v => (
          <g key={v}>
            <line x1={L} x2={W - R} y1={y(v)} y2={y(v)} stroke="#263247" strokeWidth="1" />
            <text x={L - 6} y={y(v) + 3} fill="#8b97ad" fontSize="9" textAnchor="end">{v}</text>
          </g>
        ))}
        <line x1={L} x2={W - R} y1={y(threshold)} y2={y(threshold)} stroke="#ef4444" strokeDasharray="4 3" />
        <text x={W - R} y={y(threshold) - 4} fill="#ef4444" fontSize="10" textAnchor="end">
          threshold {threshold.toFixed(2)}</text>
        {turns.length > 1 && <polyline points={pts} fill="none" stroke="#4f8cff" strokeWidth="2" />}
        {turns.map((t, i) => {
          const s = t.drift_score ?? 0;
          return (
            <g key={t.turn}>
              <circle cx={x(i)} cy={y(s)} r="4" fill={s >= threshold ? "#ef4444" : "#34d399"}>
                <title>{`turn ${t.turn}: ${s.toFixed(2)}${t.intervention ? " · " + t.intervention : ""}`}</title>
              </circle>
              {t.intervention && (
                <rect x={x(i) - 5} y={y(s) - 17} width="10" height="10" fill="#f59e0b"
                      transform={`rotate(45 ${x(i)} ${y(s) - 12})`} />
              )}
              <text x={x(i)} y={H - 8} fill="#8b97ad" fontSize="9" textAnchor="middle">{t.turn}</text>
            </g>
          );
        })}
      </svg>
    </div>
  );
}