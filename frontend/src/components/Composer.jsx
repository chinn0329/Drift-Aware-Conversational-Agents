import { useState } from "react";

export default function Composer({ onSend, busy }) {
  const [text, setText] = useState("");
  function submit() {
    if (!text.trim() || busy) return;
    onSend(text); setText("");
  }
  return (
    <div className="composer">
      <div className="composer-inner">
        <input value={text} disabled={busy} placeholder="Message both agents…"
               onChange={e => setText(e.target.value)}
               onKeyDown={e => e.key === "Enter" && submit()} />
        <span className="muted">{busy ? "scoring…" : "Enter to send"}</span>
        <button className="primary" disabled={busy} onClick={submit}>Send</button>
      </div>
    </div>
  );
}