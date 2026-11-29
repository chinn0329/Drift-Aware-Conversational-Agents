import json, re, sys, inspect

DATA = "data/raw/lost_in_conversation/data/sharded_instructions_600.json"
task = next(t for t in json.load(open(DATA, encoding="utf-8")) if t["task_id"] == "sharded-HumanEval/109")
print("TEST:\n", task["test"], "\n")

for agent in ("baseline", "drift_aware"):
    path = f"reports/replies/he109_right_shift_rep0_{agent}.txt"
    reply = open(path, encoding="utf-8").read()
    blocks = re.findall(r"```(?:python)?\n(.*?)```", reply, re.S)
    print(f"=== {agent}: {len(blocks)} code block(s)")
    ns = {}
    for b in blocks:
        try: exec(b, ns)
        except Exception as e: print("  exec error:", repr(e))
    exec(task["test"], ns)
    fns = [v for k, v in ns.items() if inspect.isfunction(v) and k != "check"]
    print("  functions found:", [f.__name__ for f in fns])
    for f in fns:
        try:
            ns["check"](f); print(f"  {f.__name__}: PASS")
        except AssertionError as e:
            print(f"  {f.__name__}: FAIL (assert)", e)
        except Exception as e:
            print(f"  {f.__name__}: ERROR", repr(e))