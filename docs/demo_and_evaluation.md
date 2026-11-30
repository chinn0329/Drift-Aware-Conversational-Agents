# Person C: Interventions, Orchestrator, Demo and Evaluation

Owner: Person C. Branch: `person-c`.
Covers `src/intervention/`, `src/orchestrator/`, `frontend/`, the batch evaluation scripts and the tests for these parts.

**Summary of findings.** The full pipeline (signals, classifier, interventions, API, UI) works end to end. On two backbones and three HumanEval tasks, the drift-aware agent did not measurably outperform the vanilla baseline. gpt-oss-20b is at ceiling, so the agents cannot be separated. On llama3.2:3b the drift-aware agent passed 16/75 runs against 12/75 for the baseline. That difference is not statistically significant, and detector-triggered and random-triggered interventions cannot be told apart. Run-to-run sampling noise is as large as any gap between conditions (details in section 8).

---

## 1. What this part does

Person A produces per-turn drift signals. Person B turns them into a calibrated `drift_score`. This part uses the score:

1. **Intervention layer**: three strategies (re-grounding, rollback, targeted clarification) and a policy that decides when and which one to fire.
2. **Orchestrator**: a FastAPI backend that runs a vanilla baseline agent and a drift-aware agent on the same messages, side by side.
3. **Demo UI**: a React app with a Conversation tab (both agents) and a Results & analysis tab (charts, gauge, intervention log), plus session download as JSON.
4. **Batch evaluation**: scripts that run scripted HumanEval conversations for both agents and grade the final answer with the benchmark's own tests, with controls for the trigger mechanism.

```
user message
   |
   +--> BaselineAgent ---------------------------> reply
   |
   +--> DriftAwareAgent
          1. LLM reply
          2. FeatureExtractor (A's FeatureBuilder) -> 5 features
          3. Classifier (B) -> drift_score, threshold, dominant_signal
          4. Policy: trigger? cooldown? cap?        -> strategy
          5. Strategy (reground / rollback / clarify) -> final reply
```

---

## 2. File map

| Path | Purpose |
|---|---|
| `src/intervention/strategies.py` | `reground`, `rollback`, `clarify` |
| `src/intervention/policy.py` | trigger gate, dominant-signal routing (`ROUTE`), cooldown, per-conversation cap, trigger modes |
| `src/intervention/stub_classifier.py` | rule-based stand-in with the same interface as B's `predict.py` |
| `src/intervention/classifier_loader.py` | picks stub or real classifier from an env flag |
| `src/orchestrator/session.py` | `BaselineAgent`, `DriftAwareAgent`, `Session` (runs both in parallel) |
| `src/orchestrator/features.py` | stub extractor and the adapter around A's `FeatureBuilder` |
| `src/orchestrator/llm.py` | `BackendLLM` (async wrapper over A's `LLMBackend`, with history truncation), `EchoLLM` (offline) |
| `src/orchestrator/api.py` | FastAPI app and the scripted `SCENARIOS` |
| `frontend/src/App.jsx`, `frontend/src/components/` | React UI |
| `run_batch.py` (project root) | batch evaluation |
| `scripts/summarize.py` | pass counts per scenario and agent for one CSV |
| `scripts/paired.py` | paired comparison and exact sign test for one CSV |
| `scripts/pooled.py` | pooled sign test across several CSVs |
| `scripts/check109.py`, `scripts/fetch.py`, `scripts/sanity.py` | grader and reply inspection helpers |
| `tests/test_intervention.py`, `tests/test_policy_and_session.py` | unit tests for this part |
| `pytest.ini` | puts the project root on the import path for pytest |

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

You also need Person B's model files: `models/latest.json` and the matching `models/<run_id>/primary.joblib`. Currently `latest.json` points to run `20261122-111754` (xgboost, threshold 0.33).

For the local model: install Ollama and run `ollama pull llama3.2:3b`.

---

## 4. Running the demo

Two terminals, both from the project root with the venv active.

### Terminal 1: backend (real mode)

```powershell
$env:USE_ECHO_LLM="0"
$env:USE_STUB_CLASSIFIER="0"
$env:USE_STUB_FEATURES="0"
uvicorn src.orchestrator.api:app --port 8000
```

- No `--reload` in real mode: each reload reloads the embedding and NLI models.
- Wait for `Application startup complete.` (30 to 90 seconds on first start).
- API docs: <http://localhost:8000/docs>

### Terminal 2: frontend

```powershell
cd frontend
npm run dev
```

Open <http://localhost:5173>. The header chip shows the real threshold (0.33 for the current model). If it shows 0.50, the stub classifier is active.

### Offline mode (no API calls, for UI work)

```powershell
$env:USE_ECHO_LLM="1"; $env:USE_STUB_CLASSIFIER="1"; $env:USE_STUB_FEATURES="1"
uvicorn src.orchestrator.api:app --reload --port 8000
```

The stub scores climb each turn, so every UI state (badges, cooldown, cap) can be tested.

### Environment flags

| Flag | Values | Effect |
|---|---|---|
| `USE_ECHO_LLM` | `1` / `0` | `1` = echo replies, no LLM calls |
| `USE_STUB_CLASSIFIER` | `1` / `0` | `1` = rule-based scores, `0` = Person B's model |
| `USE_STUB_FEATURES` | `1` / `0` | `1` = fake drifting features, `0` = Person A's extractor |
| `SILENT_NEUTRAL` | float, default `-1` | overrides `silent_commitment_ratio` live (`-1` = use the real value) |
| `BATCH_TRIGGER` | `detector` (default) / `random` / `none` | how interventions are triggered (section 6) |
| `BATCH_SEED` | int, default `0` | seed for random triggering |
| `RANDOM_P` | float, default `0.4` | per-turn firing probability in random mode |
| `BATCH_PROVIDER` | `groq` / `ollama` | backend for `run_batch.py` |
| `BATCH_MODEL` | model name | for example `llama3.2:3b` |
| `BATCH_OUT` | path | CSV for batch results |

PowerShell: set variables with `$env:NAME="value"` on separate lines (the bash form `NAME=1 command` does not work). Variables persist in that terminal. Clear batch settings before starting the demo backend:

```powershell
Remove-Item Env:BATCH_TRIGGER, Env:BATCH_SEED, Env:RANDOM_P, Env:BATCH_OUT -ErrorAction SilentlyContinue
```

`BATCH_TRIGGER` is read when `policy.py` is imported, so a leftover `random` or `none` would change the demo's behaviour.

### Using the UI

- **Conversation tab**: top indicators, scenario dropdown, both agents side by side, one shared message box.
- **Run scenario**: always starts a new session, then plays the scripted messages with a progress bar. Wait for the check mark before reading results.
- **Results & analysis tab**: drift score by turn, raw signals, "Why this score?" panel, gauge, intervention log.
- **Download JSON** (header): saves the full session (both agents, features, scores, interventions).
- Use one browser tab only: A's feature builder holds a single conversation's state.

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

- **Detector mode (default):** fires only when `explain()["intervene"]` is true (score >= `get_threshold()`). The threshold is never hard-coded.
- **Cooldown:** 2 turns after an intervention. **Cap:** 3 per conversation.
- **Random mode (`BATCH_TRIGGER=random`):** fires with probability `RANDOM_P` per turn, ignoring the detector. The strategy still comes from `ROUTE`; only the timing is randomised. Cooldown and cap still apply. Used as a control.
- **None mode (`BATCH_TRIGGER=none`):** never intervenes. Intended as a no-intervention control. This branch must be the first check in `decide`; see section 8 for why this matters.
- **Routing by dominant signal** (a design choice, not an empirically derived mapping; check `ROUTE` in `policy.py` for the current table):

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
- If a turn fails, `DriftAwareAgent.respond` restores messages, scores, counters and tracker state, so a retry starts clean. `BaselineAgent` does the same for its history.
- `respond(text, final=True)` skips the intervention gate. The batch harness uses it for the last scripted message. Scores are still computed and logged.

### Interface to Person B

```python
from src.classifier.predict import predict_drift_score, should_intervene, explain, get_threshold, TrajectoryTracker
```

One `TrajectoryTracker` per conversation. After a rollback to turn `k`, call `tracker.truncate(k)`.

### Interface to Person A

`features.py` wraps `FeatureBuilder.compute_turn_features`. It is created once per server process (models load once), reset per session, and calls run in a worker thread under a lock because the builder is stateful. The adapter appends the assistant reply to the history before computing features (matching the training pipeline), uses `n_resamples=2`, and sets `is_underspecified=True`.

---

## 7. Batch evaluation

`run_batch.py` runs the three HumanEval scenarios (105, 106, 109) through both agents without the browser, and grades each final reply with the benchmark's own `test` field (`def check(candidate)`), executed in a subprocess with a timeout. Both agents receive identical messages in the same session.

```powershell
$env:BATCH_PROVIDER="ollama"; $env:BATCH_MODEL="llama3.2:3b"
$env:BATCH_TRIGGER="detector"
$env:BATCH_OUT="reports\batch_llama.csv"
python run_batch.py 5          # 5 repeats; resumable, skips finished (scenario, rep) pairs

python scripts\summarize.py reports\batch_llama.csv
python scripts\paired.py reports\batch_llama.csv
python scripts\pooled.py reports\batch_llama.csv reports\batch_llama_random.csv
```

Rules for valid comparisons:

- **One output file per condition.** The batch resumes by `(scenario, rep)` within a file, so reusing a file silently skips runs.
- Stop uvicorn before a batch (shared API keys and models).
- Do not change scenarios, grader or model between conditions.
- Each scenario ends with "Please write the complete Python function now." Without it the benchmark shards often end on an example, the model answers in prose, and the code grader records a failure by construction.
- Interventions on the last scripted message are suppressed (`final=True`), because a clarifying question there would fail a fully specified task.
- Code extraction is lenient: fenced blocks (with or without a language tag), or the whole reply if it contains `def`.
- A run is discarded and retried if any visible reply is empty.
- Final replies are saved to `reports/replies/` for inspection. `scripts/check109.py` re-runs the benchmark test on saved replies.

---

## 8. Results

All numbers below are pass counts out of 15 task-repeat pairs per file (3 scenarios x 5 repeats), model llama3.2:3b unless stated.

### 8.1 gpt-oss-20b

On he105, he106 and he109 both agents passed in almost every run (one he105 baseline failure). The tasks are at ceiling for this model, so the agents cannot be separated. Some of these rows were produced under earlier scenario text, so rerun with the current scenarios before quoting exact counts.

### 8.2 llama3.2:3b, five files

| File | Trigger mode (by actual behaviour) | Baseline | Drift-aware | Interventions per run |
|---|---|---|---|---|
| `batch_llama.csv` | detector | 4/15 | 4/15 | 2.6 |
| `batch_llama_none.csv` | detector (see below) | 0/15 | 2/15 | 2.73 |
| `batch_llama_none2.csv` | detector (see below) | 4/15 | 2/15 | 2.67 |
| `batch_llama_random.csv` | random, p=0.4 | 2/15 | 5/15 | 1.67 |
| `batch_llama_random06.csv` | random, p=0.6 | 2/15 | 3/15 | 2.67 |

Grouped:

| Condition | Baseline | Drift-aware |
|---|---|---|
| Detector (3 files) | 8/45 | 8/45 |
| Random (2 files) | 4/30 | 8/30 |
| All (5 files) | 12/75 (16%) | 16/75 (21%) |

Per scenario (detector file `batch_llama.csv`): he105 1/5 vs 2/5, he106 3/5 vs 2/5, he109 0/5 vs 0/5.

### 8.3 Paired comparison

- Detector file: 3 pairs where only the baseline passed, 3 where only the drift-aware agent passed, 8 both failed, 1 both passed (p = 1.0).
- Pooled over four files (`batch_llama`, `_random`, `_none`, `_random06`): 6 vs 12 discordant pairs, exact sign test p = 0.238. Not significant.
- Pooling treats pairs as independent. The same 15 task-repeat slots recur in every file, though each run resamples.

### 8.4 Interpretation

- **Noise floor.** The unmonitored baseline, with identical model, prompts and tasks, scored 4, 2, 0, 2 and 4 out of 15 across the five files. Sampling noise of about 2 of 15 per file is as large as any gap between conditions.
- **Detector vs random: no difference** (8/45 vs 4/30 baseline-relative; drift-aware 8/45 vs 8/30). The detector's choice of turns showed no measurable value.
- **Drift-aware >= baseline in aggregate** (21% vs 16%), but this is not significant and also appears under random triggering, so it cannot be attributed to the detector.
- **he109 sits at the floor** for llama and at the ceiling for gpt-oss, so it carries little information either way.
- **Interventions per run were near the cap** (about 2.6 of 3) and nearly independent of outcome, consistent with a detector that flags almost every turn.

### 8.5 Control that did not work

`BATCH_TRIGGER=none` was meant to disable interventions entirely. The two files named `batch_llama_none*.csv` still show about 2.7 interventions per run because the `none` branch had not been added to `decide`, so they fell through to detector mode. Treat them as extra detector replicates. As a result, **no run exists with interventions truly disabled**, and the data cannot say whether any edge for the drift-aware agent comes from interventions or from how the two agents are run. After adding the branch, rerun one file and check for `mean interventions/run: 0.0`:

```powershell
$env:BATCH_TRIGGER="none"; $env:BATCH_OUT="reports\batch_llama_none3.csv"
python run_batch.py 5
python scripts\summarize.py reports\batch_llama_none3.csv
```

### 8.6 What would be needed to detect a real effect

With noise of about 2 of 15 per file, detecting a 20-point gap needs roughly 20 repeats per scenario per condition (hours of compute per condition). The strategy ablation (force each strategy at the trigger turns) is the right experiment for the routing table but faces the same noise problem. Both are listed as future work.

---

## 9. Deviations from the training pipeline

These affect how far the live scores can be trusted.

| Item | Training | Live demo / batch |
|---|---|---|
| Visible reply length | `max_tokens=256` | `max_tokens=700` (a reasoning model needs room to finish) |
| Confidence query | `max_tokens=6` | patched to `max_tokens=300`; with 6 tokens gpt-oss returns reasoning text and the signal collapses to the 0.8 fallback |
| History | full | old assistant replies truncated above about 14,000 characters (avoids Groq 413 errors) |
| `is_underspecified` | varied by data drop (always False, all-but-last True, unknown) | fixed to `True` every turn |
| Interventions on the last scripted turn | n/a | suppressed in batch runs (`final=True`) |
| Code extraction | n/a | lenient (fenced, untagged, or whole reply containing `def`) |
| Backbone | gpt-oss-20b, qwen, legacy rows | gpt-oss-20b and llama3.2:3b |
| Scenario | benchmark shards | shards plus a final "write the function" message |

---

## 10. Known limitations

- **Detector accuracy is near chance**: selection AUROC about 0.59, xgboost, run `20261122-111754`, threshold 0.33. A flag means "this conversation looks risky", not "the answer is wrong".
- **`silent_commitment_ratio` is fragile.** With the other features fixed, the score jumps from about 0.29 to about 0.64 when the ratio goes from 0.75 to 1.0. Within each task source its AUROC is about 0.5, so it likely acts as a marker for the benchmark type. A's clarification detector is keyword-based, so plain questions such as "What length should the list be?" count as silent commitments and the cumulative ratio stays at 1.0.
- **Mixed training data:** several backbones, extractor versions (v3, v5) and underspecification rules.
- **Off-distribution backbone:** the classifier was not trained on llama3.2:3b.
- **Routing table is an untested design choice.** Person B measured detection, not whether interventions help.
- **Rollback is barely exercised** in live runs; routing mostly produced `clarify` and `reground`.
- **Narrow evaluation:** three HumanEval tasks with hand-ordered shards, two backbones, 15 pairs per file.
- **No true no-intervention control** (section 8.5).

---

## 11. Tests

```powershell
python -m pytest tests -q
```

`pytest.ini` (project root) sets `pythonpath = .` so that plain `pytest tests -q` also works:

```ini
[pytest]
pythonpath = .
testpaths = tests
```

Without it, pytest fails with `ModuleNotFoundError: No module named 'src'` for every test file.

Coverage for this part:

| File | Covers |
|---|---|
| `tests/test_intervention.py` | no action below threshold, routing to clarify, cooldown, rollback target, rollback/clarify strategy shapes |
| `tests/test_policy_and_session.py` | 3-intervention cap, cooldown spacing (turns 1, 4, 7), `none` mode never fires, `random` mode respects cap and cooldown, final-turn suppression, restore-on-failure |

Tests for A's and B's modules (`test_signals.py`, `test_classifier.py`, `test_data_pipeline.py`) may need `xgboost` and `sentence-transformers`. Run only this part's tests with:

```powershell
python -m pytest tests/test_intervention.py tests/test_policy_and_session.py -q
```

Not yet covered: an API-level test and a live rollback case.

---

## 12. Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `USE_ECHO_LLM=1 : not recognized` | bash syntax in PowerShell. Use `$env:USE_ECHO_LLM="1"` |
| `ImportError` / `No module named 'src'` | run from the project root; use `python -m pytest`; make sure `__init__.py` files exist and `pytest.ini` is present |
| `JSONDecodeError: Unexpected UTF-8 BOM` loading `latest.json` | file saved with a BOM. Re-save as UTF-8, or read with `utf-8-sig` (the fix belongs in B's `predict.py`) |
| `413 Request too large ... TPM` from Groq | a single request over the 8,000 tokens-per-minute limit. History truncation in `llm.py` mitigates it; also lower `max_tokens` and raise `TURN_PAUSE` in `run_batch.py` |
| Repeated `Rate limited ... Rotated to Groq key` | per-minute limit; runs slow down but continue. Keys from the same organisation share quota |
| Confidence stuck at exactly 0.8 | parse fallback. Check the patched `_query_confidence` in `features.py` is applied |
| Port 8000 in use | an old server is running: `Get-Process -Name uvicorn,python | Stop-Process` |
| `BaselineAgent.respond() takes 2 positional arguments` | `respond` signature is missing `final: bool = False` in `session.py` |
| `summarize.py` shows identical output for different CSVs | an old version ignored its argument; use the current one (it prints the file name and row count first) |
| `BATCH_TRIGGER=none` still shows interventions | the `none` branch is missing from `decide` in `policy.py` |
| Unexpected interventions in the demo | a leftover `BATCH_TRIGGER=random` in the terminal; clear it (section 4) |
| UI blank or errors | F12 console; confirm the backend is on port 8000 (CORS allows `http://localhost:5173`) |
| Partial results from `fetch.py` or a batch | the scenario was still running; wait for the progress bar check mark |

---

## 13. Future work

1. Rerun the `none` control with the branch in place, to isolate the effect of interventions.
2. Strategy ablation: force each strategy at the trigger turns.
3. More repeats (about 20 per scenario per condition) for detector vs none.
4. A task source with its own grader (for example `lcb_medium`), where B's signals separated failures best.
5. Re-check `models/latest.json` against the newest report folder (`20261122-220402`) and rerun checks if Person B retrains.
6. Demo fallback: a recorded run and a replay mode that loads a saved session JSON.

---

## 14. Items for Persons A and B

- **A:** the clarification detector misses plain questions; confidence is parsed with `max_tokens=6`, which fails on reasoning models; which rule set `is_underspecified` in the final dataset; which `n_resamples` and model produced the newest rows.
- **B:** `latest.json` saved with a BOM; `latest.json` points to run `20261122-111754` while a newer report folder `20261122-220402` exists; the score cliff at `silent_commitment_ratio == 1.0`; consider retraining without that feature, or with `trajectory_features: true`.