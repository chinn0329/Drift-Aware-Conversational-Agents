# scripts/pooled.py
import sys, pandas as pd
from math import comb
files = sys.argv[1:]
ob = od = 0
for f in files:
    p = pd.read_csv(f).pivot_table(index=["scenario", "rep"], columns="agent", values="passed", aggfunc="first").dropna().astype(int)
    b = int(((p.baseline == 1) & (p.drift_aware == 0)).sum()); d = int(((p.baseline == 0) & (p.drift_aware == 1)).sum())
    print(f"{f}: only_baseline={b} only_drift={d}"); ob += b; od += d
n = ob + od
k = min(ob, od)
p = min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0
print(f"POOLED: only_baseline={ob} only_drift={od} exact sign test p={p:.3f}")