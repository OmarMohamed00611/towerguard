# features.py - cleaning, labeling and feature engineering (used by training AND by the live server)
import numpy as np, pandas as pd

KPIS = ["temperature_c", "power_kw", "battery_v", "packet_loss_pct", "rssi_dbm", "traffic_load_pct"]
HORIZON = 24            # we want to warn at least this many hours before a failure

def clean(df):
    df = df.sort_values(["tower_id", "timestamp"]).copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df.loc[(df.temperature_c > 80) | (df.temperature_c < -20), "temperature_c"] = np.nan   # impossible values
    # fill small gaps with the last known value of the SAME tower (never look into the future)
    df[KPIS + ["humidity_pct"]] = df.groupby("tower_id")[KPIS + ["humidity_pct"]].transform(lambda s: s.ffill(limit=3))
    return df

def add_label(df):
    """label = 1 when a failure starts within the next HORIZON hours."""
    df = df.copy()
    start = (df.outage == 1) & (df.groupby("tower_id").outage.shift(1).fillna(0) == 0)   # first hour of each outage
    df["is_start"] = start.astype(int)
    fut = df.groupby("tower_id").is_start.transform(lambda s: s[::-1].rolling(HORIZON, min_periods=1).max()[::-1].shift(-1))
    df["label"] = fut.fillna(0).astype(int)
    return df

def add_features(df):
    """turn raw KPIs into 'what happened during the last hours' numbers."""
    df = df.copy()
    g = df.groupby("tower_id")
    new = {}
    for c in KPIS:
        new[f"{c}_mean6"] = g[c].transform(lambda s: s.rolling(6, min_periods=3).mean())
        new[f"{c}_std6"] = g[c].transform(lambda s: s.rolling(6, min_periods=3).std())
        new[f"{c}_max6"] = g[c].transform(lambda s: s.rolling(6, min_periods=3).max())
        new[f"{c}_mean24"] = g[c].transform(lambda s: s.rolling(24, min_periods=12).mean())
        new[f"{c}_std24"] = g[c].transform(lambda s: s.rolling(24, min_periods=12).std())
        new[f"{c}_delta6"] = df[c] - g[c].shift(6)
        new[f"{c}_delta24"] = df[c] - g[c].shift(24)
    new["hour"] = df.timestamp.dt.hour
    df = pd.concat([df, pd.DataFrame(new, index=df.index)], axis=1)
    return df

FEATURES = None
def feature_columns(df):
    return [c for c in df.columns if c in KPIS or c == "hour" or any(c.endswith(s) for s in ("_mean6", "_std6", "_max6", "_mean24", "_std24", "_delta6", "_delta24"))]

def build_dataset(path="../data/tower_kpis.csv"):
    df = pd.read_csv(path)
    df = add_features(add_label(clean(df)))
    feats = feature_columns(df)
    df = df[(df.outage == 0)].dropna(subset=feats).reset_index(drop=True)   # rows during an outage are not 'predictable'
    return df, feats

if __name__ == "__main__":
    df, feats = build_dataset()
    print(df.shape, "features:", len(feats), "positive rate: %.2f%%" % (100 * df.label.mean()))
    df.to_pickle("../data/dataset.pkl")
