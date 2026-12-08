import asyncio, uuid
from dataclasses import dataclass, field
from src.intervention import strategies as S
from src.intervention.policy import decide, PolicyState, rollback_target
import os, json, time
def _snap(msgs, n=300):
    return [{"role": m["role"], "content": m["content"][:n]} for m in msgs]

@dataclass
class TurnRecord:
    turn: int
    user: str
    reply: str
    features: dict | None = None
    drift_score: float | None = None
    threshold: float | None = None
    dominant_signal: str | None = None
    contributions: dict | None = None
    intervention: str | None = None      # reground / rollback / clarify
    reason: str | None = None
    history_before: list | None = None
    history_after: list | None = None

class BaselineAgent:
    def __init__(self, llm): self.llm, self.messages, self.turns = llm, [], []
    async def respond(self, text):
        self.messages.append({"role": "user", "content": text})
        reply = await self.llm.chat(self.messages)
        self.messages.append({"role": "assistant", "content": reply})
        rec = TurnRecord(len(self.turns) + 1, text, reply)
        self.turns.append(rec); return rec

    async def respond(self, text, final: bool = False):
        n = len(self.messages)
        try:
            self.messages.append({"role": "user", "content": text})
            reply = await self.llm.chat(self.messages)
            self.messages.append({"role": "assistant", "content": reply})
            rec = TurnRecord(len(self.turns) + 1, text, reply)
            self.turns.append(rec); return rec
        except Exception:
            del self.messages[n:]
            raise

class DriftAwareAgent:
    def __init__(self, llm, clf, extractor):
        self.llm, self.clf, self.ex = llm, clf, extractor
        self.messages, self.turns, self.scores = [], [], []
        self.tracker = clf.TrajectoryTracker()
        self.pstate, self.prev_conf = PolicyState(), None
        self.turn_no = 0

    async def respond(self, text, final: bool = False):
        # snapshot, so a failed turn leaves no half-written state behind
        saved_messages = list(self.messages)
        saved_scores = list(self.scores)
        saved_turn_no = self.turn_no
        saved_prev_conf = self.prev_conf
        saved_pstate = (self.pstate.last_turn, self.pstate.count)
        try:
            self.messages.append({"role": "user", "content": text})
            reply = await self.llm.chat(self.messages)

            self.turn_no += 1
            turn = self.turn_no          # counts user messages, unaffected by guard/rollback edits

            raw = await self.ex.compute(self.messages, reply, self.prev_conf)
            self.prev_conf = raw["confidence"]
            feats = self.tracker.update(raw)
            info = self.clf.explain(feats)
            self.scores.append(info["drift_score"])

            rec = TurnRecord(turn, text, reply, raw, info["drift_score"], info["threshold"],
                             info["dominant_signal"], info["contributions"])

            d = None if final else decide(info, turn, self.pstate)
            if d:
                orig_reply = reply
                before = _snap(self.messages + [{"role": "assistant", "content": orig_reply}])
                if d.action == "rollback":
                    k = rollback_target(self.scores[:-1], info["threshold"])
                    res = await S.rollback(self.llm, self.messages, k)
                    self.tracker.truncate(k)
                    self.scores = self.scores[:k]
                elif d.action == "clarify":
                    res = await S.clarify(self.llm, self.messages)
                else:
                    res = await S.reground(self.llm, self.messages)
                self.messages = res.messages
                reply = res.reply
                after = _snap(self.messages + [{"role": "assistant", "content": reply}])
                d.reason = f"{d.reason} · history {len(before)} -> {len(after)} msgs"
                rec.reply, rec.intervention, rec.reason = reply, res.action, d.reason
                rec.history_before, rec.history_after = before, after
            self.messages.append({"role": "assistant", "content": reply})
            self.turns.append(rec)

            # optional evidence log for the report
            try:
                os.makedirs("reports", exist_ok=True)
                with open("reports/demo_logs.jsonl", "a", encoding="utf-8") as fh:
                    fh.write(json.dumps({"ts": time.time(), "turn": rec.turn,
                                         "score": rec.drift_score, "signal": rec.dominant_signal,
                                         "action": rec.intervention}) + "\n")
            except OSError:
                pass
            return rec

        except Exception as e:
            print("DRIFT AGENT ERROR:", repr(e), flush=True)
            self.messages = saved_messages
            self.scores = saved_scores
            self.turn_no = saved_turn_no
            self.prev_conf = saved_prev_conf
            self.pstate.last_turn, self.pstate.count = saved_pstate
            try:
                self.tracker.truncate(saved_turn_no)   # forget the failed turn
            except Exception:
                pass
            raise

class Session:
    def __init__(self, llm, clf, extractor):
        self.id = uuid.uuid4().hex[:8]
        self.baseline = BaselineAgent(llm)
        self.drift = DriftAwareAgent(llm, clf, extractor)

    async def send(self, text, final: bool = False):
        b, d = await asyncio.gather(self.baseline.respond(text, final), self.drift.respond(text, final))
        return {"baseline": b, "drift_aware": d}