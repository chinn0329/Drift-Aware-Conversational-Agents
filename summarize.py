import pandas as pd
df = pd.read_csv("reports/batch_llama.csv")
print(df.groupby(["scenario", "agent"]).passed.agg(["sum", "count", "mean"]).round(2))
print(df.groupby("agent").passed.agg(["sum", "count", "mean"]).round(2))
d = df[df.agent == "drift_aware"]
print("mean interventions/run:", d.n_interventions.mean().round(2))
print(d.groupby("passed").n_interventions.mean())