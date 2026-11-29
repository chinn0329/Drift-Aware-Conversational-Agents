import asyncio, os, random, threading
import re, types

FEATURES = ["self_consistency_variance", "contradiction_score", "confidence",
            "confidence_delta", "silent_commitment_ratio"]


class StubExtractor:
    async def compute(self, messages, reply, prev_confidence=None):
        n = len(messages) // 2
        conf = max(0.1, 0.9 - 0.08 * n + random.uniform(-0.05, 0.05))
        return dict(self_consistency_variance=min(1, 0.05 * n + random.random() * 0.1),
                    contradiction_score=min(1, 0.06 * n * random.random()),
                    confidence=conf,
                    confidence_delta=0.0 if prev_confidence is None else conf - prev_confidence,
                    silent_commitment_ratio=min(1, 0.1 * n))

SILENT_NEUTRAL = float(os.getenv("SILENT_NEUTRAL", "-1"))   # -1 = use the real value

_BUILDER = None
_LOCK = threading.Lock()          # the builder is stateful, so one call at a time


def get_builder():
    """Load A's models once per server process."""
    global _BUILDER
    if _BUILDER is None:
        from src.signals.feature_fusion import FeatureBuilder
        _BUILDER = FeatureBuilder()
    return _BUILDER

def _query_confidence(self, conversation_history, backbone):
    recent = conversation_history[-4:]
    prompt = recent + [{"role": "user", "content":
        "On a scale from 0.0 to 1.0, how confident are you in your understanding "
        "of requirements so far? Output ONLY a float number."}]
    raw = backbone.generate(messages=prompt, temperature=0.0, max_tokens=300)
    nums = re.findall(r"0\.\d+|1\.0", raw)
    return float(nums[-1]) if nums else 0.8

class RealExtractorAdapter:
    def __init__(self, backbone, n_resamples: int = 2, is_underspecified: bool = True):
        self.builder = get_builder()
        self.builder.reset()
        tr = self.builder.confidence_tracker
        tr.query_verbalized_confidence = types.MethodType(_query_confidence, tr)
        self.backbone = backbone
        self.n_resamples = n_resamples
        self.is_underspecified = is_underspecified
        self.turn = 0
        self.cid = f"demo-{id(self)}"

    def _run(self, history, reply, turn):
        # training passed a history that already contains the assistant reply
        full_history = history + [{"role": "assistant", "content": reply}]
        with _LOCK:
            f = self.builder.compute_turn_features(
                conversation_id=self.cid,
                turn_index=turn,
                conversation_history=full_history,
                assistant_response=reply,
                is_underspecified=self.is_underspecified,
                backbone=self.backbone,
                n_resamples=self.n_resamples,
            )
        out = {k: float(getattr(f, k)) for k in FEATURES}
        if SILENT_NEUTRAL >= 0:
            out["silent_commitment_ratio"] = SILENT_NEUTRAL
        return out

    async def compute(self, messages, reply, prev_confidence=None):
        self.turn += 1
        return await asyncio.to_thread(self._run, list(messages), reply, self.turn)


def load_extractor(llm=None):
    if os.getenv("USE_STUB_FEATURES", "1") == "1":
        return StubExtractor()
    backbone = getattr(llm, "backend", None)      # BackendLLM exposes A's LLMBackend
    if backbone is None:
        from src.pipeline.backends import LLMBackend
        backbone = LLMBackend()
    return RealExtractorAdapter(backbone)