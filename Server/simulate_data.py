# simulate_data.py - creates a realistic fake dataset of cell-tower KPIs.
# usage: python simulate_data.py   (writes ../data/tower_kpis.csv and ../data/failures.csv)
import numpy as np, pandas as pd

rng = np.random.default_rng(42)          # fixed seed: everybody gets the same data
N_TOWERS, DAYS = 60, 180
HOURS = DAYS * 24
t = np.arange(HOURS)
start = pd.Timestamp("2026-01-01 00:00")

rows, failures = [], []
for tower in range(N_TOWERS):
    hod = t % 24
    # ---- normal behaviour -------------------------------------------------
    ambient = 24 + 7 * np.sin(2 * np.pi * (hod - 9) / 24) + 4 * np.sin(2 * np.pi * t / (24 * 365)) \
              + rng.normal(0, 1, HOURS)
    load = np.clip(0.5 + 0.3 * np.sin(2 * np.pi * (hod - 14) / 24) + rng.normal(0, 0.07, HOURS), 0.05, 1)
    temp = ambient + 10 * load + rng.normal(0, 0.8, HOURS)
    power = 2.0 + 1.5 * load + 0.05 * (temp - 30) + rng.normal(0, 0.08, HOURS)
    battery = 53.6 + rng.normal(0, 0.12, HOURS)
    loss = np.abs(0.5 + 1.5 * load ** 2 + rng.normal(0, 0.25, HOURS))
    rssi = -70 + rng.normal(0, 1.5, HOURS)
    humid = np.clip(55 + 15 * np.sin(2 * np.pi * (hod - 3) / 24) + rng.normal(0, 4, HOURS), 10, 100)

    # ---- harmless spikes (a hot afternoon, a stadium crowd): cause false alarms ----
    for _ in range(rng.integers(8, 16)):
        s = rng.integers(0, HOURS - 8); d = rng.integers(3, 8)
        kind = rng.choice(["heat", "crowd"])
        if kind == "heat":
            temp[s:s + d] += rng.uniform(5, 10)
        else:
            load[s:s + d] = np.clip(load[s:s + d] + 0.35, 0, 1)
            loss[s:s + d] += rng.uniform(2, 5); power[s:s + d] += 0.5

    # ---- real failures --------------------------------------------------------
    outage = np.zeros(HOURS, dtype=int)
    T = int(rng.integers(100, 400))
    while True:
        T += int(rng.integers(300, 900))             # time between failures
        if T >= HOURS - 20: break
        ftype = rng.choice(["cooling", "power", "backhaul"])
        sudden = rng.random() < 0.15                  # 15% give almost no warning
        D = int(rng.integers(2, 8)) if sudden else int(rng.integers(24, 73))
        repair = int(rng.integers(4, 13))
        idx = np.arange(max(0, T - D), T)
        p = ((idx - (T - D)) / D) ** 1.5              # degradation grows from 0 to 1
        if ftype == "cooling":
            temp[idx] += 18 * p; power[idx] += 0.8 * p
        elif ftype == "power":
            battery[idx] -= 3.5 * p; battery[idx] += rng.normal(0, 0.4 * p)
            power[idx] += 0.5 * p + rng.normal(0, 0.2 * p)
        else:
            loss[idx] += 12 * p; rssi[idx] -= 8 * p
        end = min(HOURS, T + repair)
        outage[T:end] = 1
        loss[T:end] = 100; power[T:end] = 0.3; rssi[T:end] = -110
        failures.append((tower, ftype, start + pd.Timedelta(hours=T), repair))

    df = pd.DataFrame({
        "timestamp": start + pd.to_timedelta(t, unit="h"), "tower_id": tower,
        "temperature_c": temp, "power_kw": power, "battery_v": battery,
        "packet_loss_pct": np.clip(loss, 0, 100), "rssi_dbm": rssi,
        "traffic_load_pct": load * 100, "humidity_pct": humid, "outage": outage})
    rows.append(df)

data = pd.concat(rows, ignore_index=True)
# ---- real data is messy: add missing values and a few sensor glitches ----------
for col in ["temperature_c", "power_kw", "battery_v", "packet_loss_pct", "rssi_dbm", "humidity_pct"]:
    miss = rng.random(len(data)) < 0.02
    data.loc[miss, col] = np.nan
glitch = rng.random(len(data)) < 0.001
data.loc[glitch, "temperature_c"] = 999.0            # broken sensor value
num = ["temperature_c","power_kw","battery_v","packet_loss_pct","rssi_dbm","traffic_load_pct","humidity_pct"]
data[num] = data[num].round(3)
data.to_csv("../data/tower_kpis.csv", index=False)
pd.DataFrame(failures, columns=["tower_id", "type", "failure_time", "repair_hours"]).to_csv("../data/failures.csv", index=False)
print(len(data), "rows,", len(failures), "failures,", int(glitch.sum()), "glitches,", int(data.isna().sum().sum()), "missing cells")
