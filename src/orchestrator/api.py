import os
from dataclasses import asdict
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from src.orchestrator.session import Session
from src.orchestrator.features import load_extractor
from src.orchestrator.llm import BackendLLM, EchoLLM
from src.intervention.classifier_loader import load_classifier
from src.orchestrator.llm import BackendLLM, EchoLLM

app = FastAPI(title="Drift-aware demo")
app.add_middleware(CORSMiddleware, allow_origins=["http://localhost:5173"],
                   allow_methods=["*"], allow_headers=["*"])
SESSIONS: dict[str, Session] = {}
clf = load_classifier()
if os.getenv("USE_STUB_FEATURES", "1") != "1":
    from src.orchestrator.features import get_builder
    get_builder()

class Msg(BaseModel):
    text: str

SCENARIOS = {
    "he105_digits_to_names": [
        "Turn digits into names in a list",
        "Starting with a list of numbers",
        "Sort numbers if they're between 1 and 9",
        "Then flip the list around",
        "Use the words for numbers: One to Nine",
        "If the list is empty, just give back an empty list",
        "Ignore any weird numbers that aren't between 1 and 9",
        "For instance, from [1, -1, 55] you'll get ['One']",
        "Please write the complete Python function now.",
    ],
    "he106_factorial_list": [
        "Create a list of length n",
        "The function needs a number n as input",
        "Use factorials for even indices",
        "Sum numbers up to i for odd indices",
        "Indexing begins at 1, not 0",
        "Factorials are products from 1 to i",
        "For instance, the list for n=5 should be [1, 2, 6, 24, 15]",
        "Please write the complete Python function now.",
    ],
    "he109_right_shift": [
        "Can we sort the array with right shifts?",
        "We're dealing with an array of numbers",
        "These numbers are in a random order to start with",
        "You can do right shifts as many times as you want",
        "A right shift moves each number one spot to the right",
        "The last number goes to the front during a right shift",
        "Return True if sorting is possible with right shifts, otherwise False",
        "An empty array should return True",
        "All numbers in the list are unique",
        "For example, [3, 4, 5, 1, 2] can be sorted with right shifts to give True",
        "Please write the complete Python function now.",
    ],
}

@app.post("/session")
def new_session():
    llm = EchoLLM() if os.getenv("USE_ECHO_LLM") == "1" else BackendLLM(model_name="openai/gpt-oss-20b")
    s = Session(llm, clf, load_extractor(llm))
    SESSIONS[s.id] = s
    return {"session_id": s.id, "threshold": clf.get_threshold()}

@app.post("/session/{sid}/message")
async def message(sid: str, body: Msg):
    s = SESSIONS.get(sid)
    if not s: raise HTTPException(404, "unknown session")
    out = await s.send(body.text)
    return {k: asdict(v) for k, v in out.items()}

@app.get("/scenarios")
def scenarios(): return SCENARIOS

@app.get("/session/{sid}")
def state(sid: str):
    s = SESSIONS[sid]
    return {"baseline": [asdict(t) for t in s.baseline.turns],
            "drift_aware": [asdict(t) for t in s.drift.turns],
            "threshold": clf.get_threshold()}

@app.get("/sessions")
def list_sessions():
    return list(SESSIONS.keys())