const key = m => m.role + "|" + m.content;

function Column({ title, msgs, other, kind }) {
  const otherKeys = new Set(other.map(key));
  return (
    <div>
      <div className="muted" style={{ marginBottom: 6 }}>{title} · {msgs.length} messages</div>
      <div className="hist">
        {msgs.map((m, i) => {
          const changed = !otherKeys.has(key(m));
          const cls = changed ? (kind === "before" ? "hist-gone" : "hist-new") : "";
          return (
            <div key={i} className={`hist-row ${cls}`}>
              <span className="hist-role">{m.role}</span>
              <span>{m.content.length > 140 ? m.content.slice(0, 140) + "…" : m.content}</span>
            </div>
          );
        })}
      </div>
    </div>
  );
}

export default function HistoryDiff({ turns }) {
  const rows = turns.filter(t => t.intervention && t.history_before && t.history_after);
  if (!rows.length) return null;
  return (
    <div className="card" style={{ marginTop: 16 }}>
      <b>What the intervention did to the model's context</b>
      <div className="muted" style={{ margin: "4px 0 10px" }}>
        Left: the history the model had. Right: what it sees after the intervention.
        Red = removed, green = added. The chat panels keep showing the old turns.
      </div>
      {rows.map((t, i) => (
        <details key={t.turn} style={{ marginBottom: 8 }} open={i === rows.length - 1}>
                <summary>
            <span className="badge" style={{ background: `var(--${t.intervention})` }}>{t.intervention}</span>
            {" "}turn {t.turn} · {t.history_before.length} → {t.history_after.length} messages
          </summary>
          <div className="hist-grid">
            <Column title="Before" msgs={t.history_before} other={t.history_after} kind="before" />
            <Column title="After" msgs={t.history_after} other={t.history_before} kind="after" />
          </div>
        </details>
      ))}
    </div>
  );
}