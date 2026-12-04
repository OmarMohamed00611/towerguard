# train_models.py - baseline rule + 3 ML models, time-based split, threshold choice, saves best model
import numpy as np, pandas as pd, joblib, json
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.metrics import precision_recall_curve, average_precision_score, roc_auc_score, precision_score, recall_score, f1_score
from features import build_dataset

df, feats = build_dataset()
# ---- split by TIME (never random!): train = first 70%, validation = next 15%, test = last 15% ----
t1, t2 = df.timestamp.quantile([0.70, 0.85])
tr, va, te = df[df.timestamp <= t1], df[(df.timestamp > t1) & (df.timestamp <= t2)], df[df.timestamp > t2]
print("rows train/val/test:", len(tr), len(va), len(te), "| positives:", tr.label.sum(), va.label.sum(), te.label.sum())

# ---- baseline: a fixed engineering rule (what a technician would write; thresholds tuned on train by baseline.py) ----
def rule(d):
    return ((d.temperature_c > 42) | (d.packet_loss_pct > 6) | (d.battery_v < 53)).astype(int)

models = {
    "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced")),
    "Random Forest": RandomForestClassifier(n_estimators=200, min_samples_leaf=5, class_weight="balanced", n_jobs=-1, random_state=42),
    "Gradient Boosting": HistGradientBoostingClassifier(max_iter=200, learning_rate=0.08, class_weight="balanced", random_state=42),
}
results, probs = {}, {}
for name, m in models.items():
    m.fit(tr[feats], tr.label)
    probs[name] = m.predict_proba(te[feats])[:, 1]
    results[name] = {"PR-AUC": average_precision_score(te.label, probs[name]), "ROC-AUC": roc_auc_score(te.label, probs[name])}
pb = rule(te)
results["Rule (baseline)"] = {"precision": precision_score(te.label, pb), "recall": recall_score(te.label, pb), "f1": f1_score(te.label, pb)}
for k, v in results.items(): print(k, {a: round(b, 3) for a, b in v.items()})

# ---- choose the best model on validation PR-AUC, then the threshold on validation ----
best = max(models, key=lambda n: average_precision_score(va.label, models[n].predict_proba(va[feats])[:, 1]))
pv = models[best].predict_proba(va[feats])[:, 1]
p, r, th = precision_recall_curve(va.label, pv)
f1 = 2 * p[:-1] * r[:-1] / (p[:-1] + r[:-1] + 1e-9)
TH = float(th[f1.argmax()])
print("best model:", best, "| chosen threshold: %.3f" % TH)
pred = (probs[best] >= TH).astype(int)
final = {"best": best, "threshold": TH, "precision": precision_score(te.label, pred), "recall": recall_score(te.label, pred),
         "f1": f1_score(te.label, pred), "pr_auc": results[best]["PR-AUC"], "roc_auc": results[best]["ROC-AUC"]}
print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in final.items()})
joblib.dump({"model": models[best], "features": feats, "threshold": TH}, "../models/tower_model.pkl")
json.dump(final, open("../models/metrics.json", "w"), indent=1)
te = te.assign(prob=probs[best], pred=pred, rule=pb)
te.to_pickle("../data/test_scored.pkl")
pd.to_pickle({k: (precision_recall_curve(te.label, v)) for k, v in probs.items()}, "../data/pr_curves.pkl")
imp = None
if best == "Random Forest": imp = models[best].feature_importances_
elif best == "Logistic Regression": imp = np.abs(models[best][-1].coef_[0])
else:
    from sklearn.inspection import permutation_importance
    s = va.sample(8000, random_state=1)
    imp = permutation_importance(models[best], s[feats], s.label, scoring="average_precision", n_repeats=3, random_state=1, n_jobs=-1).importances_mean
pd.Series(imp, index=feats).sort_values(ascending=False).to_csv("../models/importance.csv")
