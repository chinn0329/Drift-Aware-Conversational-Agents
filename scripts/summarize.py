import sys
import pandas as pd

path = sys.argv[1] if len(sys.argv) > 1 else "reports/batch_results.csv"
df = pd.read_csv(path)
print("file:", path, "| rows:", len(df))

print(df.groupby(["scenario", "agent"]).passed.agg(["sum", "count"]))
print()
print(df.groupby("agent").passed.agg(["sum", "count", "mean"]).round(2))

d = df[df.agent == "drift_aware"]
print("\nmean interventions/run:", round(d.n_interventions.mean(), 2))
print(d.groupby("passed").n_interventions.agg(["mean", "count"]).round(2))