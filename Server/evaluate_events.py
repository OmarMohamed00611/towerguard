# evaluate_events.py - judge the model like an operator: did we warn BEFORE each failure? how early? how many false alarms?
import pandas as pd, numpy as np, json
te = pd.read_pickle("../data/test_scored.pkl").sort_values(["tower_id", "timestamp"])
H = 24
def event_report(col):
    caught, leads, fa = 0, [], 0
    n_fail = 0
    for tid, g in te.groupby("tower_id"):
        g = g.reset_index(drop=True)
        starts = g.index[g.is_start == 1]        # failure starts that are inside the rows (outage rows were removed)
        # a failure = a place where label switches 1 -> disappears (outage rows removed); use label blocks instead
        blocks = (g.label.diff().fillna(0) == 1) | ((g.label == 1) & (g.index == 0))
        for b in g.index[blocks]:
            n_fail += 1
            seg = g.iloc[b:b + H]
            hit = seg[seg[col] == 1]
            if len(hit):
                caught += 1; leads.append((seg.timestamp.iloc[-1] - hit.timestamp.iloc[0]).total_seconds() / 3600 + 1)
        alert = (g[col] == 1)
        ep = alert & ~alert.shift(1, fill_value=False)           # first hour of each alert episode
        # false-alarm episode = episode that starts when no failure is coming in the next 24 h
        fa += int((ep & (g.label == 0)).sum())
    weeks = (te.timestamp.max() - te.timestamp.min()).days / 7 * te.tower_id.nunique()
    return n_fail, caught, (np.median(leads) if leads else 0), fa / weeks, leads
out = {}
for col, name in [("rule", "Rule (baseline)"), ("pred", "Gradient Boosting")]:
    n, c, lead, fa, leads = event_report(col)
    out[name] = {"failures": n, "caught": c, "detect_rate": c / n, "median_lead_h": lead, "false_alarms_per_tower_week": fa}
    print(name, out[name])
json.dump(out, open("../models/event_metrics.json", "w"), indent=1)
pd.to_pickle(event_report("pred")[4], "../data/leads.pkl")
