FEATURES = ["self_consistency_variance", "contradiction_score", "confidence",
            "confidence_delta", "silent_commitment_ratio"]
_THRESHOLD = 0.5

class TrajectoryTracker:                 # pass-through, like B's tracker for non-trajectory models
    def update(self, feats): return dict(feats)
    def truncate(self, k): pass

def get_threshold(): return _THRESHOLD

def _contribs(f):
    return {
        "self_consistency": min(1.0, f["self_consistency_variance"] * 2),
        "contradiction":    f["contradiction_score"],
        "confidence":       max(0.0, min(1.0, (1 - f["confidence"]) + max(0, -f["confidence_delta"]))),
        "silent_commitment": f["silent_commitment_ratio"],
    }

def predict_drift_score(f) -> float:
    c = _contribs(f)
    return max(0.0, min(1.0, sum(c.values()) / len(c) * 1.6))

def should_intervene(f) -> bool:
    return predict_drift_score(f) >= get_threshold()

def explain(f):
    c = _contribs(f); s = predict_drift_score(f)
    return {"drift_score": s, "threshold": get_threshold(), "intervene": s >= get_threshold(),
            "dominant_signal": max(c, key=c.get) if s >= get_threshold() else None,
            "contributions": c}