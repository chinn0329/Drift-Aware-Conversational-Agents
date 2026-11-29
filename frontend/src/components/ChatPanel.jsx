import { useEffect, useRef } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";

const COLORS = { reground: "var(--reground)", rollback: "var(--rollback)", clarify: "var(--clarify)" };

export default function ChatPanel({ title, subtitle, turns, busy, showBadges }) {
  const ref = useRef(null);
  useEffect(() => { if (ref.current) ref.current.scrollTop = ref.current.scrollHeight; }, [turns, busy]);

  return (
    <div className="card">
      <div style={{ marginBottom: 10 }}>
        <h3 style={{ fontSize: 16 }}>{title}</h3>
        <div className="muted">{subtitle}</div>
      </div>
      <div className="chat" ref={ref}>
        {turns.length === 0 && (
  <div className="empty">
    <div style={{ fontSize: 22 }}>💬</div>
    <div>Waiting for the first message</div>
  </div>
)}
        {turns.map(t => (
          <div key={t.turn} style={{ display: "flex", flexDirection: "column", gap: 4 }}>
            <div className="msg-user">{t.user}</div>
            {showBadges && t.intervention && (
              <span className="badge" style={{ background: COLORS[t.intervention], alignSelf: "flex-start" }}>
                {t.intervention} · {t.reason}
              </span>
            )}
            <div className={`msg-ai md ${showBadges && t.intervention ? "msg-flag" : ""}`}>
  <ReactMarkdown remarkPlugins={[remarkGfm]}>{t.reply}</ReactMarkdown>
</div>
            {showBadges && t.drift_score != null && (
              <div className={`msg-ai md ${showBadges && t.intervention ? "msg-flag" : ""}`}>turn {t.turn} · drift score {t.drift_score.toFixed(2)}</div>
            )}
          </div>
        ))}
        {busy && <div className="typing"><span /><span /><span /></div>}
      </div>
    </div>
  );
}