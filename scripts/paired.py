import sys
import pandas as pd
from math import comb

path = sys.argv[1] if len(sys.argv) > 1 else "reports/batch_llama.csv"
df = pd.read_csv(path)

# one row per (scenario, rep) with the two agents side by side
p = df.pivot_table(index=["scenario", "rep"], columns="agent", values="passed", aggfunc="first").dropna()
p = p.astype(int)

both_pass = int(((p.baseline == 1) & (p.drift_aware == 1)).sum())
both_fail = int(((p.baseline == 0) & (p.drift_aware == 0)).sum())
only_base = int(((p.baseline == 1) & (p.drift_aware == 0)).sum())
only_drift = int(((p.baseline == 0) & (p.drift_aware == 1)).sum())

print(f"pairs: {len(p)}")
print(f"both pass:        {both_pass}")
print(f"both fail:        {both_fail}")
print(f"only baseline:    {only_base}")
print(f"only drift-aware: {only_drift}")

# exact two-sided sign test on the discordant pairs (McNemar exact)
n = only_base + only_drift
if n:
    k = min(only_base, only_drift)
    pval = min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)
    print(f"exact sign test on {n} discordant pairs: p = {pval:.3f}")
else:
    print("no discordant pairs: the agents behaved identically on every run")

print("\nper scenario (only_baseline / only_drift):")
for sc, g in p.groupby(level="scenario"):
    print(f"  {sc}: {int(((g.baseline==1)&(g.drift_aware==0)).sum())} / {int(((g.baseline==0)&(g.drift_aware==1)).sum())}")