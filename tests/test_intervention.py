from src.intervention.policy import decide, PolicyState, rollback_target
from src.intervention import stub_classifier as clf
import asyncio
from src.intervention import strategies as S

def test_below_threshold_no_action():
    f = dict(self_consistency_variance=0, contradiction_score=0, confidence=1,
             confidence_delta=0, silent_commitment_ratio=0)
    assert decide(clf.explain(f), 0, PolicyState()) is None

def test_routes_to_clarify():
    f = dict(self_consistency_variance=0.1, contradiction_score=0.2, confidence=0.7,
             confidence_delta=0, silent_commitment_ratio=1.0)
    d = decide(clf.explain(f), 3, PolicyState())
    assert d and d.action == "clarify"

def test_cooldown():
    f = dict(self_consistency_variance=1, contradiction_score=1, confidence=0,
             confidence_delta=-1, silent_commitment_ratio=1)
    s = PolicyState()
    assert decide(clf.explain(f), 3, s) is not None
    assert decide(clf.explain(f), 4, s) is None

def test_rollback_target():
    assert rollback_target([0.1, 0.2, 0.8], 0.5) == 2

class FakeLLM:
    async def chat(self, messages): return "ok"

def test_rollback_and_clarify_shapes():
    msgs = [{"role": "user", "content": "a"}, {"role": "assistant", "content": "x"},
            {"role": "user", "content": "b"}, {"role": "assistant", "content": "y"},
            {"role": "user", "content": "c"}]
    r = asyncio.run(S.rollback(FakeLLM(), msgs, 1))
    assert r.action == "rollback" and len(r.messages) == 1
    c = asyncio.run(S.clarify(FakeLLM(), msgs))
    assert c.action == "clarify" and c.messages[-1]["role"] == "user"