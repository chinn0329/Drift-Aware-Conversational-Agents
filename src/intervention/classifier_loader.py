import os
def load_classifier():
    if os.getenv("USE_STUB_CLASSIFIER", "1") == "1":
        from src.intervention import stub_classifier as m
    else:
        from src.classifier import predict as m
    return m