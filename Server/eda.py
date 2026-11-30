# eda.py - Exploratory Data Analysis: LOOK at the data before modelling.
import pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
df = pd.read_csv("../data/tower_kpis.csv", parse_dates=["timestamp"])
fl = pd.read_csv("../data/failures.csv", parse_dates=["failure_time"])
print(df.shape); print(df.describe().T[["count", "mean", "min", "max"]].round(2))
print("missing % per column:\n", (df.isna().mean() * 100).round(2))
print("temperature > 80 (sensor glitches):", (df.temperature_c > 80).sum())
print("failures per type:\n", fl.type.value_counts())
# one failing tower: plot 6 days around a cooling failure
f = fl[fl.type == "cooling"].iloc[3]
d = df[(df.tower_id == f.tower_id) & (df.timestamp > f.failure_time - pd.Timedelta(days=4)) & (df.timestamp < f.failure_time + pd.Timedelta(days=1))]
fig, ax = plt.subplots(3, 1, figsize=(8, 6), sharex=True)
for a, c in zip(ax, ["temperature_c", "power_kw", "packet_loss_pct"]):
    a.plot(d.timestamp, d[c]); a.axvline(f.failure_time, color="red", ls="--"); a.set_ylabel(c)
plt.tight_layout(); plt.savefig("../figures/eda_example.png", dpi=150)
