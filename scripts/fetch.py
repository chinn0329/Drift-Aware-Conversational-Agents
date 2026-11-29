import json, re, inspect, io, contextlib, urllib.request
get = lambda u: json.load(urllib.request.urlopen("http://localhost:8000" + u))
ds = [(s, get(f"/session/{s}")) for s in get("/sessions")]
sid, d = max(ds, key=lambda x: len(x[1]["drift_aware"]))
print("session", sid, "turns:", len(d["baseline"]), len(d["drift_aware"]))
for side in ("baseline", "drift_aware"):
    if len(d[side]) < 7:
        print(side, "INCOMPLETE, wait for scoring... to disappear"); continue
    ns, res = {}, []
    with contextlib.redirect_stdout(io.StringIO()):
        for b in re.findall(r"```python\n(.*?)```", d[side][-1]["reply"], re.S):
            try: exec(b, ns)
            except Exception: pass
    for f in [v for v in ns.values() if inspect.isfunction(v)]:
        try: res.append((f.__name__, f(5)))
        except Exception as e: res.append((f.__name__, f"error: {e}"))
    print(side, "PASS" if any(r == [1, 2, 6, 24, 15] for _, r in res) else "FAIL", res)