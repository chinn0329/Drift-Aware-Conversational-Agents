import asyncio
import pytest
from src.intervention import policy
from src.intervention.policy import decide, PolicyState
from src.orchestrator.session import DriftAwareAgent

INFO = {"drift_score": 0.9, "threshold": 0.33, "intervene": True,
        "dominant_signal": "self_consistency", "contributions": {}}


@pytest.fixture(autouse=True)
def detector_mode(monkeypatch):
    monkeypatch.setattr(policy, "TRIGGER_MODE", "detector")


def fires(n_turns, **kw):
    s, out = PolicyState(), []
    for t in range(1, n_turns + 1):
        out.append(decide(INFO, t, s, **kw) is not None)
    return out


def test_cap_is_three():
    assert sum(fires(30)) == 3


def test_cooldown_spacing():
    assert [i + 1 for i, f in enumerate(fires(12)) if f] == [1, 4, 7]


def test_none_mode_never_fires(monkeypatch):
    monkeypatch.setattr(policy, "TRIGGER_MODE", "none")
    assert sum(fires(30)) == 0


def test_random_mode_respects_cap_and_cooldown(monkeypatch):
    monkeypatch.setattr(policy, "TRIGGER_MODE", "random")
    monkeypatch.setattr(policy, "RANDOM_P", 1.0)
    f = fires(30)
    assert sum(f) == 3
    assert [i + 1 for i, x in enumerate(f) if x] == [1, 4, 7]


def test_random_mode_ignores_detector(monkeypatch):
    monkeypatch.setattr(policy, "TRIGGER_MODE", "random")
    monkeypatch.setattr(policy, "RANDOM_P", 0.0)
    assert sum(fires(30)) == 0


# ---- session-level fakes -------------------------------------------------
class FakeLLM:
    async def chat(self, messages):
        return "ok"


class FakeTracker:
    def update(self, f): return dict(f)
    def truncate(self, k): pass


class FakeClf:
    TrajectoryTracker = FakeTracker
    def explain(self, f): return dict(INFO)
    def get_threshold(self): return 0.33


class FakeEx:
    async def compute(self, messages, reply, prev):
        return dict(self_consistency_variance=0.5, contradiction_score=0.0,
                    confidence=0.8, confidence_delta=0.0, silent_commitment_ratio=0.0)


class BrokenEx:
    async def compute(self, messages, reply, prev):
        raise RuntimeError("boom")


def test_final_turn_suppresses_intervention():
    a = DriftAwareAgent(FakeLLM(), FakeClf(), FakeEx())
    rec = asyncio.run(a.respond("hello", final=True))
    assert rec.intervention is None
    assert rec.drift_score == INFO["drift_score"]      # still scored and logged


def test_non_final_turn_can_intervene():
    a = DriftAwareAgent(FakeLLM(), FakeClf(), FakeEx())
    rec = asyncio.run(a.respond("hello"))
    assert rec.intervention is not None


def test_failed_turn_leaves_no_state():
    a = DriftAwareAgent(FakeLLM(), FakeClf(), BrokenEx())
    with pytest.raises(RuntimeError):
        asyncio.run(a.respond("hello"))
    assert a.messages == [] and a.scores == [] and a.turn_no == 0 and a.turns == []