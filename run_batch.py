import os, sys, csv, time, asyncio, subprocess, textwrap, re, tempfile, json
import json as _json
os.environ.setdefault("USE_ECHO_LLM", "0")
os.environ["USE_STUB_CLASSIFIER"] = "0"
os.environ["USE_STUB_FEATURES"] = "0"

from src.orchestrator.api import SCENARIOS            # loads A's models once
from src.orchestrator.session import Session
from src.orchestrator.features import load_extractor
from src.orchestrator.llm import BackendLLM
from src.intervention.classifier_loader import load_classifier

PROVIDER = os.getenv("BATCH_PROVIDER", "groq")
MODEL = os.getenv("BATCH_MODEL", "openai/gpt-oss-20b")
OUT = os.getenv("BATCH_OUT", "reports/batch_results.csv")
TURN_PAUSE = 5          # seconds between turns (eases rate limits)
RUN_RETRIES = 2

DATA = "data/raw/lost_in_conversation/data/sharded_instructions_600.json"
SCENARIO_TASK = {
    "he105_digits_to_names": "sharded-HumanEval/105",
    "he106_factorial_list":  "sharded-HumanEval/106",
    "he109_right_shift":     "sharded-HumanEval/109",
}
_all = _json.load(open(DATA, encoding="utf-8"))
TASKS = {k: next(t for t in _all if t["task_id"] == v) for k, v in SCENARIO_TASK.items()}
TESTS = TASKS    # so the existing `name not in TESTS` check still works

GRADER = r'''
import json, sys, io, re, inspect, contextlib
blocks = json.load(open(sys.argv[1]))
task = json.load(open(sys.argv[2]))
m = re.findall(r"def\s+(\w+)\s*\(", task["prompt"])
entry = m[-1] if m else None
ns = {}
with contextlib.redirect_stdout(io.StringIO()):
    for b in blocks:
        try: exec(b, ns)
        except Exception: pass
    try: exec(task["test"], ns)
    except Exception: print("BADTEST"); sys.exit()
check = ns.get("check")
if check is None:
    print("NOCHECK"); sys.exit()
fns = [v for k, v in ns.items() if inspect.isfunction(v) and k != "check"]
fns.sort(key=lambda f: f.__name__ != entry)      # entry-point name first
ok = False
for f in fns:
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            check(f)
        ok = True; break
    except BaseException:
        continue
print("PASS" if ok else "FAIL")
'''

def grade(reply, task):
    blocks = re.findall(r"```(?:python)?\n(.*?)```", reply or "", re.S)
    if not blocks and "def " in (reply or ""):
        blocks = [reply]
    if not blocks and "def " in (reply or ""):
        blocks = [reply]      # bare code with no fence
    with tempfile.TemporaryDirectory() as d:
        g, b, t = (os.path.join(d, n) for n in ("g.py", "b.json", "t.json"))
        open(g, "w", encoding="utf-8").write(GRADER)
        open(b, "w", encoding="utf-8").write(json.dumps(blocks))
        open(t, "w", encoding="utf-8").write(_json.dumps({"prompt": task["prompt"], "test": task["test"]}))
        try:
            r = subprocess.run([sys.executable, g, b, t], capture_output=True, text=True, timeout=30)
        except subprocess.TimeoutExpired:
            return False
        out = r.stdout.strip()
        if out in ("BADTEST", "NOCHECK"):
            raise RuntimeError("grader problem: " + out)    # fail loudly, don't record a fake FAIL
        return out.endswith("PASS")
    

async def one_run(name, steps, llm, clf):
    s = Session(llm, clf, load_extractor(llm))    # fresh trackers per run
    t0 = time.time()
    for i, text in enumerate(steps):
        await s.send(text, final=(i == len(steps) - 1))
        await asyncio.sleep(TURN_PAUSE)
    return s, time.time() - t0

def done_keys():
    if not os.path.exists(OUT): return set()
    with open(OUT, encoding="utf-8") as f:
        return {(r["scenario"], int(r["rep"])) for r in csv.DictReader(f)}
        
BAD = "(model returned an empty reply)"

def run_is_clean(s):
    replies = [t.reply for t in s.baseline.turns + s.drift.turns]
    return all(r and r != BAD for r in replies)

def main(reps):
    os.makedirs("reports", exist_ok=True)
    llm, clf = BackendLLM(provider=PROVIDER, model_name=MODEL), load_classifier()
    fields = ["ts", "scenario", "rep", "agent", "passed", "n_turns", "n_interventions",
              "actions", "scores", "elapsed_s", "model", "provider", "trigger_mode"]
    new = not os.path.exists(OUT)
    done = done_keys()
    with open(OUT, "a", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        if new: w.writeheader()
        for rep in range(reps):
            for name, steps in SCENARIOS.items():
                if name not in TESTS or (name, rep) in done:
                    continue
                for attempt in range(RUN_RETRIES + 1):
                    try:
                        s, el = asyncio.run(one_run(name, steps, llm, clf)); break
                    except Exception as e:
                        print(f"[{name} rep{rep}] attempt {attempt+1} failed: {e!r}", flush=True)
                        s = None; time.sleep(30)
                if s is None or not run_is_clean(s):
                    print(f"[{name} rep{rep}] discarded: empty replies (rate/token limit)", flush=True)
                    time.sleep(120)
                    continue
                dt = s.drift.turns
                for agent, turns in (("baseline", s.baseline.turns), ("drift_aware", dt)):
                    acts = [t.intervention for t in turns if getattr(t, "intervention", None)]
                    os.makedirs("reports/replies", exist_ok=True)
                    open(f"reports/replies/{MODEL.replace('/', '_').replace(':', '_')}_{name}_rep{rep}_{agent}.txt", "w", encoding="utf-8").write(turns[-1].reply or "")
                    w.writerow({
                        "ts": int(time.time()), "scenario": name, "rep": rep, "agent": agent,
                        "passed": int(grade(turns[-1].reply, TESTS[name])),
                        "n_turns": len(turns),
                        "n_interventions": len(acts) if agent == "drift_aware" else 0,
                        "actions": "|".join(acts) if agent == "drift_aware" else "",
                        "scores": "|".join(f"{t.drift_score:.2f}" for t in dt) if agent == "drift_aware" else "",
                        "elapsed_s": round(el),
                        "model": MODEL, "provider": PROVIDER,
                        "trigger_mode": os.getenv("BATCH_TRIGGER", "detector"),
                    })
                fh.flush()
                print(f"[{name} rep{rep}] done in {el:.0f}s", flush=True)

if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 5)