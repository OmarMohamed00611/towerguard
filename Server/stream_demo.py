# stream_demo.py - pretends to be the live network: sends one tower's data hour by hour to the API and prints alerts.
# usage: python stream_demo.py 17        (17 = tower id from the test period)
import sys, requests, pandas as pd
tid = int(sys.argv[1]) if len(sys.argv) > 1 else 0
te = pd.read_pickle("../data/test_scored.pkl")
raw = pd.read_csv("../data/tower_kpis.csv", parse_dates=["timestamp"])
t0 = te.timestamp.min()
tower = raw[(raw.tower_id == tid) & (raw.timestamp >= t0 - pd.Timedelta(hours=48))].reset_index(drop=True)
cols = ["timestamp", "tower_id", "temperature_c", "power_kw", "battery_v", "packet_loss_pct", "rssi_dbm", "traffic_load_pct", "humidity_pct"]
for i in range(48, len(tower)):
    window = tower.iloc[i - 47:i + 1]
    if tower.outage.iloc[i] == 1: print(window.timestamp.iloc[-1], "OUTAGE"); continue
    w = window[cols].assign(timestamp=window.timestamp.astype(str)).astype(object)
    payload = {"readings": w.where(w.notna(), None).to_dict("records")}   # NaN -> null (valid JSON)
    r = requests.post("http://localhost:5000/predict", json=payload).json()
    if r.get("alert"): print(window.timestamp.iloc[-1], "ALERT risk =", r["risk"])
