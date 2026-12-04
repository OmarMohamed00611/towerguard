# check_leakage.py - proves the features of hour t do not use anything from hours after t.
import pandas as pd, numpy as np
from features import clean, add_features, feature_columns
raw = pd.read_csv("../data/tower_kpis.csv").query("tower_id == 3").head(300).copy()
raw["outage"] = 0
a = add_features(clean(raw))
changed = raw.copy()
changed.loc[changed.index[200:], ["temperature_c", "packet_loss_pct", "battery_v"]] = 0     # destroy the FUTURE (rows 200+)
b = add_features(clean(changed))
feats = feature_columns(a)
same = np.allclose(a.iloc[:200][feats].fillna(-1), b.iloc[:200][feats].fillna(-1))
print("features of the past unchanged by the future:", same)
assert same, "LEAKAGE: some feature looks into the future"
