from dataclasses import dataclass
import os, random
TRIGGER_MODE = os.getenv("BATCH_TRIGGER", "detector")   # detector | random
_rng = random.Random(int(os.getenv("BATCH_SEED", "0")))
RANDOM_P = float(os.getenv("RANDOM_P", "0.4"))          # per-turn fire probability
ROUTE = {                      # dominant signal -> strategy
    "contradiction":     "rollback",   # earlier assumption contradicted -> undo it
    "silent_commitment": "clarify",    # model guessed on underspecified input -> ask
    "self_consistency":  "reground",   # unstable answers -> restate facts
    "confidence":        "reground",
}

@dataclass
class PolicyState:
    last_turn: int = -99
    count: int = 0

@dataclass
class Decision:
    action: str
    reason: str

def decide(info: dict, turn: int, state: PolicyState,
           cooldown: int = 2, max_per_conv: int = 3) -> Decision | None:
    if TRIGGER_MODE == "none":
        return None
    if TRIGGER_MODE == "random":
        fire = _rng.random() < RANDOM_P
    else:
        fire = info["intervene"]
    if not fire:
        return None
    if state.count >= max_per_conv or turn - state.last_turn <= cooldown:
        return None                                   # avoid intervention loops
    action = ROUTE.get(info["dominant_signal"], "reground")
    forced = os.getenv("DEMO_FORCE_ACTION")          # demo only: reground | rollback | clarify
    if forced and turn >= int(os.getenv("DEMO_FORCE_FROM_TURN", "4")):
        action = forced
    state.last_turn, state.count = turn, state.count + 1
    return Decision(action, f"{info['dominant_signal']} (score {info['drift_score']:.2f} ≥ {info['threshold']:.2f})")

def rollback_target(scores: list[float], threshold: float) -> int:
    """Last turn whose score was still under the threshold (0 if none)."""
    for t in range(len(scores) - 1, -1, -1):
        if scores[t] < threshold:
            return t + 1          # keep turns up to and including t
    return 0