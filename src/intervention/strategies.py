from dataclasses import dataclass
from typing import Protocol

Message = dict  # {"role": "user"|"assistant"|"system", "content": str}

class LLM(Protocol):
    async def chat(self, messages: list[Message]) -> str: ...

@dataclass
class InterventionResult:
    action: str                 # "reground" | "rollback" | "clarify"
    messages: list[Message]     # new history to continue from (WITHOUT the final assistant reply)
    reply: str                  # what the user sees
    rollback_to_turn: int | None = None

def _user_text(messages):
    return "\n".join(f"- {m['content']}" for m in messages if m["role"] == "user")

async def reground(llm: LLM, messages: list[Message]) -> InterventionResult:
    """Restate everything the user actually said, forbid unstated assumptions, regenerate."""
    summary = await llm.chat([{"role": "user", "content":
        "List, as short bullets, every requirement the user has EXPLICITLY stated below. "
        "Do not add anything that was not stated.\n\n" + _user_text(messages)}])
    guard = {"role": "system", "content":
        "Re-grounding note. The user's confirmed requirements are:\n" + summary +
        "\nIgnore earlier assumptions that conflict with this list. Do not assume anything not listed."}
    new_msgs = messages[:-1] + [guard] + messages[-1:]   # guard before the latest user turn
    # if last message is an assistant reply, drop it and regenerate
    while new_msgs and new_msgs[-1]["role"] == "assistant":
        new_msgs.pop()
    reply = await llm.chat(new_msgs)
    return InterventionResult("reground", new_msgs, reply)

PREFIX = "Here is everything I have told you so far, treat it as one request:\n"

def _user_items(messages):
    items = []
    for m in messages:
        if m["role"] != "user":
            continue
        c = m["content"]
        if c.startswith(PREFIX):
            items += [ln[2:] for ln in c[len(PREFIX):].splitlines() if ln.startswith("- ")]
        else:
            items.append(c)
    return items

async def rollback(llm: LLM, messages: list[Message], to_turn: int) -> InterventionResult:
    """Discard turns after `to_turn`, keep user info as a condensed single message, regenerate."""
    kept = messages[: 2 * to_turn]                       # 2 messages per turn (user+assistant)
    later_user = [m for m in messages[2 * to_turn:] if m["role"] == "user"]
    condensed = {"role": "user", "content": PREFIX + "\n".join(f"- {t}" for t in _user_items(kept + later_user))}
    new_msgs = [condensed]
    reply = await llm.chat(new_msgs)
    return InterventionResult("rollback", new_msgs, reply, rollback_to_turn=to_turn)

async def clarify(llm: LLM, messages: list[Message]) -> InterventionResult:
    """Do not answer. Ask ONE targeted question about the missing information."""
    q = await llm.chat(messages + [{"role": "system", "content":
        "Do NOT answer yet. Identify the single most important piece of information that is "
        "missing or ambiguous, and ask the user exactly one short clarifying question."}])
    return InterventionResult("clarify", messages[:-1] if messages[-1]["role"] == "assistant" else messages, q)