# Person C: Interventions, Orchestrator and Demo

Owner: Person C. Branch: `person-c`.
Covers `src/intervention/`, `src/orchestrator/`, `frontend/`, and the batch evaluation scripts.

---

## 1. What this part does

Person A produces per-turn drift signals. Person B turns them into a calibrated `drift_score`. This part uses the score:

1. **Intervention layer**: three strategies (re-grounding, rollback, targeted clarification) and a policy that decides when and which one to fire.
2. **Orchestrator**: a FastAPI backend that runs a vanilla baseline agent and a drift-aware agent on the same messages, side by side.
3. **Demo UI**: a React app with a Conversation tab (both agents) and a Results & analysis tab (charts, gauge, intervention log).
4. **Batch evaluation**: a script that runs scripted HumanEval conversations for both agents and grades the final answer with the benchmark's own tests.

```
user message
   |
   +--> BaselineAgent ---------------------------> reply
   |
   +--> DriftAwareAgent
          1. LLM reply
          2. FeatureExtractor (A's FeatureBuilder) -> 5 features
          3. Classifier (B) -> drift_score, threshold, dominant_signal
          4. Policy: score >= threshold? cooldown? cap?  -> strategy
          5. Strategy (reground / rollback / clarify) -> final reply
```

---

## 2. File map

| Path | Purpose |
|---|---|
| `src/intervention/strategies.py` | `reground`, `rollback`, `clarify` |
| `src/intervention/policy.py` | threshold gate, dominant-signal routing (`ROUTE`), cooldown, per-conversation cap |
| `src/intervention/stub_classifier.py` | rule-based stand-in with the same interface as B's `predict.py` |
| `src/intervention/classifier_loader.py` | picks stub or real classifier from an env flag |
| `src/orchestrator/session.py` | `BaselineAgent`, `DriftAwareAgent`, `Session` (runs both in parallel) |
| `src/orchestrator/features.py` | stub extractor and the adapter around A's `FeatureBuilder` |
| `src/orchestrator/llm.py` | `BackendLLM` (async wrapper over A's `LLMBackend`), `EchoLLM` (offline) |
| `src/orchestrator/api.py` | FastAPI app and the scripted `SCENARIOS` |
| `frontend/src/` | React UI (`App.jsx` and `components/`) |
| `run_batch.py` | batch evaluation (may live in `scripts/`, see section 7) |
| `scripts/summarize.py`, `scripts/fetch.py`, `scripts/check109.py`, `scripts/sanity.py` | evaluation helpers |
| `tests/test_intervention.py` | unit tests for policy and strategies |

---

## 3. Setup

Requirements: Python 3.12, Node.js, and either Groq API keys or a local Ollama install.

```powershell
cd D:\AIML_EL\Drift-Aware-Conversational-Agents
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -r requirements-classifier.txt
pip install fastapi "uvicorn[standard]" pydantic pyyaml pytest pytest-asyncio httpx openai python-dotenv

cd frontend
npm install
npm install react-markdown remark-gfm
cd ..
```

Create a `.env` in the project root (never commit it):

```
GROQ_API_KEY=...
GROQ_API_KEY_2=...      # optional, up to _4
LOCAL_MODEL_ENDPOINT=http://localhost:11434/v1   # optional, for Ollama
```

You also need Person B's model files: `models/latest.json` and the matching `models/<run_id>/primary.joblib`.

---

## 4. Running the demo

You need two terminals, both from the project root with the venv active.

### Terminal 1: backend (real mode)

```powershell
$env:USE_ECHO_LLM="0"
$env:USE_STUB_CLASSIFIER="0"
$env:USE_STUB_FEATURES="0"
uvicorn src.orchestrator.api:app --port 8000
```

- Do not use `--reload` in real mode: every reload reloads the embedding and NLI models.
- Wait for `Application startup complete.` (30 to 90 seconds on first start).
- API docs: <http://localhost:8000/docs>

### Terminal 2: frontend

```powershell
cd frontend
npm run dev
```

Open <http://localhost:5173>. The chip in the header shows the real threshold (0.33 for the current model). If it shows 0.50, the stub classifier is active.

### Offline mode (no API calls, for UI work)

```powershell
$env:USE_ECHO_LLM="1"; $env:USE_STUB_CLASSIFIER="1"; $env:USE_STUB_FEATURES="1"
uvicorn src.orchestrator.api:app --reload --port 8000
```

The stub scores climb with each turn, so every UI state (badges, cooldown, cap) can be tested.

### Environment flags

| Flag | Values | Effect |
|---|---|---|
| `USE_ECHO_LLM` | `1` / `0` | `1` = echo replies, no LLM calls |
| `USE_STUB_CLASSIFIER` | `1` / `0` | `1` = rule-based scores, `0` = Person B's model |
| `USE_STUB_FEATURES` | `1` / `0` | `1` = fake drifting features, `0` = Person A's extractor |
| `SILENT_NEUTRAL` | float, default `-1` | overrides `silent_commitment_ratio` live (`-1` = use real value) |
| `BATCH_PROVIDER` | `groq` / `ollama` | backend for `run_batch.py` |
| `BATCH_MODEL` | model name | for example `llama3.2:3b` |
| `BATCH_OUT` | path | CSV for batch results |

PowerShell syntax note: set variables with `$env:NAME="value"` on separate lines. The bash form `NAME=1 command` does not work.

### Using the UI

- **Conversation tab**: top indicators, scenario dropdown, both agents side by side, one shared message box.
- **Run scenario**: always starts a new session, then plays the scripted messages with a progress bar. Wait for the check mark before reading results.
- **Results & analysis tab**: drift score by turn, raw signals, "Why this score?" panel, gauge, intervention log.
- **Download JSON** (header): saves the full session (both agents, features, scores, interventions). Use it to share runs.
- Do not open two tabs at once: A's feature builder holds one conversation's state.

---

## 5. API

| Endpoint | Description |
|---|---|
| `POST /session` | create a session, returns `session_id` and `threshold` |
| `POST /session/{id}/message` | body `{"text": "..."}`, returns both agents' turn records |
| `GET /session/{id}` | full state of one session |
| `GET /sessions` | list of session ids |
| `GET /scenarios` | scripted scenarios for the dropdown |

Quick test from PowerShell:

```powershell
$s = Invoke-RestMethod -Method Post http://localhost:8000/session
Invoke-RestMethod -Method Post "http://localhost:8000/session/$($s.session_id)/message" `
  -ContentType "application/json" -Body '{"text":"hello"}' | ConvertTo-Json -Depth 6
```

---

## 6. Design

### Policy (`src/intervention/policy.py`)

- Fires only when `explain()["intervene"]` is true (score >= `get_threshold()`). The threshold is never hard-coded.
- Cooldown: 2 turns after an intervention.
- Cap: 3 interventions per conversation.
- Routing by dominant signal (a design choice, not an empirically derived mapping; check `ROUTE` in `policy.py` for the current table):

| Dominant signal | Strategy |
|---|---|
| `contradiction` | rollback |
| `silent_commitment` | clarify |
| `self_consistency` | reground |
| `confidence` | reground |

### Strategies (`src/intervention/strategies.py`)

- **reground**: summarises what the user explicitly said, inserts it as a guard message, regenerates the reply.
- **rollback**: discards turns after a clean turn, condenses everything the user said into one message, regenerates.
- **clarify**: withholds an answer and asks one targeted question.

### Turn counting and failure safety

- The turn number is an explicit counter (`turn_no`), not derived from message count, because guard messages and rollbacks change the history length.
- If a turn fails, `DriftAwareAgent.respond` restores messages, scores, counters and tracker state, so a retry starts clean.
- `respond(text, final=True)` skips the intervention gate (used by the batch harness for the last scripted message). Scores are still computed and logged.

### Interface to Person B

```python
from src.classifier.predict import predict_drift_score, should_intervene, explain, get_threshold, TrajectoryTracker
```

One `TrajectoryTracker` per conversation. After a rollback to turn `k`, call `tracker.truncate(k)`.

### Interface to Person A

`features.py` wraps `FeatureBuilder.compute_turn_features`. It is created once per server process (models load once), reset per session, and calls run in a thread under a lock because the builder is stateful. The adapter appends the assistant reply to the history before computing features, matching the training pipeline, uses `n_resamples=2`, and sets `is_underspecified=True`.

---

## 7. Batch evaluation

`run_batch.py` runs the three HumanEval scenarios (105, 106, 109) through both agents without the browser and grades the final reply with the benchmark's own `test` field (`def check(candidate)`), executed in a subprocess with a timeout.

```powershell
# local weak model
$env:BATCH_PROVIDER="ollama"
$env:BATCH_MODEL="llama3.2:3b"
$env:BATCH_OUT="reports\batch_llama.csv"
python run_batch.py 5          # 5 repeats; resumable, skips finished (scenario, rep) pairs

python scripts\summarize.py reports\batch_llama.csv
```

Notes:

- Stop uvicorn before running a batch (shared API keys and models).
- If `run_batch.py` has been moved into `scripts/`, run it from the project root as `python -m scripts.run_batch 5` (needs `scripts/__init__.py`), or keep it in the root.
- Replies are saved to `reports/replies/` for inspection. `scripts/check109.py` re-runs the benchmark test on saved replies.
- A run is discarded and retried if any visible reply is empty.
- Each scenario ends with the message "Please write the complete Python function now." Without it, the benchmark shards often end on an example and the model answers in prose, which the code grader marks as a failure.

---

## 8. Results so far

These are early results with small samples. They show the pipeline works, not that the method helps.

| Backbone | Scenario | Baseline | Drift-aware |
|---|---|---|---|
| gpt-oss-20b | he105, he106, he109 | all runs passed except one he105 baseline failure | all runs passed |
| llama3.2:3b | he105 | 1/5 | 2/5 |
| llama3.2:3b | he106 | 3/5 | 2/5 |
| llama3.2:3b | he109 | 0/5 | 0/5 |
| llama3.2:3b | **total** | **4/15** | **4/15** |

Interpretation:

- gpt-oss-20b is at ceiling on these tasks, so the agents cannot be separated.
- On llama3.2:3b the result is a tie. The per-scenario differences are one or two runs and go in opposite directions.
- Interventions averaged about 2.6 per run (cap 3) and were nearly independent of outcome. The detector fires on almost every turn, which fits a near-chance classifier.
- Early gpt-oss rows were produced under earlier scenario text and are not strictly comparable to later ones. Rerun with the current scenarios before quoting them.

---

## 9. Deviations from the training pipeline

These affect how far the live scores can be trusted. State them in the report.

| Item | Training | Live demo / batch |
|---|---|---|
| Visible reply length | `max_tokens=256` | `max_tokens=700` (reasoning model needs room to finish) |
| Confidence query | `max_tokens=6` | patched to `max_tokens=300`; with 6 tokens gpt-oss returns reasoning text and the signal collapses to a fallback of 0.8 |
| History | full | old assistant replies truncated above about 14,000 characters (avoids Groq 413 errors) |
| `is_underspecified` | varied by data drop | fixed to `True` every turn |
| Interventions on the last scripted turn | n/a | suppressed in batch runs (`final=True`) |
| Code extraction | n/a | lenient: fenced blocks, or the whole reply if it contains `def` |
| Backbone | gpt-oss-20b, qwen, legacy rows | gpt-oss-20b and llama3.2:3b |
| Extra scenario step | none | final "write the function" message |

---

## 10. Known limitations

- **Detector accuracy is near chance** (selection AUROC about 0.59, xgboost, run `20261122-111754`, threshold 0.33). A flag means "this conversation looks risky", not "the answer is wrong".
- **`silent_commitment_ratio` is fragile.** Holding the other features fixed, the score jumps from about 0.29 to about 0.64 when the ratio goes from 0.75 to 1.0. Within each source its AUROC is about 0.5, so it likely acts as a marker for the benchmark type. A's clarification detector is keyword-based, so plain questions such as "What length should the list be?" count as silent commitments, and the cumulative ratio stays at 1.0.
- **The training data mixes backbones, extractor versions (v3, v5) and underspecification rules.**
- **The classifier was not trained on llama3.2:3b**, so its scores there are off-distribution.
- **The routing table has no empirical backing yet.** Person B measured detection, not whether interventions help.
- **Rollback has barely been exercised** in live runs.
- Only three HumanEval tasks are covered by the live evaluation, with hand-scripted shard order.

---

## 11. Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `USE_ECHO_LLM=1 : not recognized` | bash syntax in PowerShell. Use `$env:USE_ECHO_LLM="1"` |
| `ImportError` on `src.*` | run from the project root; make sure `src/__init__.py` and subpackage `__init__.py` files exist |
| `JSONDecodeError: Unexpected UTF-8 BOM` loading `latest.json` | file saved with a BOM. Re-save as UTF-8, or read with `utf-8-sig` (fix belongs in B's `predict.py`) |
| `413 Request too large ... TPM` from Groq | single request over the 8,000 tokens-per-minute limit. History truncation in `llm.py` mitigates it; also lower `max_tokens` and raise `TURN_PAUSE` in `run_batch.py` |
| Repeated `Rate limited ... Rotated to Groq key` | per-minute limit; runs are slow but continue. Keys from the same organisation share quota |
| Confidence stuck at exactly 0.8 | confidence parse fallback. Check the patched `_query_confidence` in `features.py` is applied |
| Port 8000 in use | an old server is running: `Get-Process -Name uvicorn,python | Stop-Process` |
| `BaselineAgent.respond() takes 2 positional arguments` | `respond` signature missing `final: bool = False` in `session.py` |
| UI blank or errors | F12 console; confirm the backend is on port 8000 (CORS allows `http://localhost:5173`) |
| Partial results from `fetch.py` / batch | the scenario was still running; wait for the progress bar check mark |

---

## 12. Tests

```powershell
pytest tests/test_intervention.py -q
```

Currently covers: no action below threshold, routing to clarify, cooldown, rollback target, and the shapes of the rollback and clarify strategies. Not yet covered: the 3-intervention cap, restore-on-failure, final-turn suppression, and an API test.

---

## 13. Planned next steps

1. Paired comparison of baseline vs drift-aware results (which runs flipped).
2. Random-trigger control: fire interventions at random turns with the same cap, to see whether the detector adds anything.
3. Intervention ablation: force each strategy at the trigger turns and compare pass rates.
4. More unit tests (cap, failure restore, final-turn suppression, API).
5. Re-check `models/latest.json` against the newest report folder, and rerun checks if Person B retrains.
6. Demo fallback: a recorded run and a replay mode that loads a saved session JSON.

---

## 14. Items for Persons A and B

- **A**: the clarification detector misses plain questions; confidence is parsed with `max_tokens=6`, which fails on reasoning models; which rule set `is_underspecified` in the final dataset; which `n_resamples` and model produced the newest rows.
- **B**: `latest.json` saved with a BOM; `latest.json` points to run `20261122-111754` while a newer report folder `20261122-220402` exists; the score cliff at `silent_commitment_ratio == 1.0`; consider retraining without that feature, or with `trajectory_features: true`.