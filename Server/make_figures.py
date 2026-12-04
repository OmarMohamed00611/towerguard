# make_figures.py - all report figures (diagrams + result plots)
import json, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
plt.rcParams["font.family"] = "Liberation Serif"
NAVY = "#1F3864"; C = {"o": "#FDE9D0", "b": "#DCE6F5", "g": "#E2F0E4", "p": "#E8E0F0", "y": "#EDEDED"}

def box(ax, x, y, w, h, text, c="b", fs=9):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.15", fc=C[c], ec=NAVY, lw=1.2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs)
def arrow(ax, x1, y1, x2, y2, dash=False, txt=None):
    ax.annotate("", (x2, y2), (x1, y1), arrowprops=dict(arrowstyle="-|>", color=NAVY, lw=1.3, ls="--" if dash else "-"))
    if txt: ax.text((x1 + x2) / 2, (y1 + y2) / 2 + 0.18, txt, ha="center", fontsize=7.5)
def canvas(w, h, title):
    f, ax = plt.subplots(figsize=(w, h)); ax.set_xlim(0, w); ax.set_ylim(0, h); ax.axis("off")
    ax.set_title(title, fontsize=11, fontweight="bold", color=NAVY); return f, ax

# 1. ML in one picture
f, ax = canvas(9, 2.6, "Machine learning in one picture")
box(ax, .2, 1.0, 2.0, 1.1, "Past examples\n(KPIs + what happened)", "o"); box(ax, 3.2, 1.0, 2.0, 1.1, "Learning\nalgorithm", "p")
box(ax, 6.2, 1.0, 2.5, 1.1, "Trained model\n(a formula with\nlearned numbers)", "b")
arrow(ax, 2.2, 1.55, 3.2, 1.55); arrow(ax, 5.2, 1.55, 6.2, 1.55)
ax.text(4.5, 0.4, "Later: new KPIs go into the model, a risk score comes out", ha="center", fontsize=9, style="italic")
f.savefig("../figures/fig_ml_idea.png", dpi=170, bbox_inches="tight"); plt.close(f)

# 2. system block diagram
f, ax = canvas(10, 4.4, "TowerGuard - System Block Diagram")
box(ax, .2, 2.6, 2.1, 1.2, "Cell towers\n(60 simulated)\nKPIs every hour", "o"); box(ax, 3.0, 2.6, 2.1, 1.2, "Data store\n(CSV / database)", "y")
box(ax, 5.8, 2.6, 2.1, 1.2, "Cleaning +\nfeature\nengineering", "b"); box(ax, 8.2, 2.6, 1.6, 1.2, "ML model\n(risk 0 - 1)", "p")
arrow(ax, 2.3, 3.2, 3.0, 3.2); arrow(ax, 5.1, 3.2, 5.8, 3.2); arrow(ax, 7.9, 3.2, 8.2, 3.2)
box(ax, 5.8, .5, 2.1, 1.2, "Flask API\n/predict", "g"); box(ax, 8.2, .5, 1.6, 1.2, "Alert to the\nmaintenance\nteam", "g")
box(ax, 3.0, .5, 2.1, 1.2, "Training script\n(offline, once a\nweek / month)", "p")
arrow(ax, 9.0, 2.6, 7.9, 1.4, txt=None); arrow(ax, 7.9, 1.1, 8.2, 1.1); arrow(ax, 4.05, 2.6, 4.05, 1.7, dash=True); arrow(ax, 5.1, 1.1, 5.8, 1.1, dash=True)
ax.text(.2, .9, "Solid arrow = live data path\nDashed arrow = offline training path", fontsize=8)
f.savefig("../figures/fig_system.png", dpi=170, bbox_inches="tight"); plt.close(f)

# 3. stage map
f, ax = canvas(10.5, 2.2, "Stage Map and Dependencies")
names = ["1\nProblem +\nML basics", "2\nData\n(simulator)", "3\nExplore +\nclean", "4\nLabels +\nfeatures", "5\nBaseline\nrule", "6\nML\nmodels", "7\nEvaluate\n+ threshold", "8\nAPI +\nlive demo", "9\nFinal test\n+ report"]
cols = ["o", "o", "b", "b", "y", "p", "p", "g", "g"]
for i, (n, c) in enumerate(zip(names, cols)):
    box(ax, .1 + i * 1.15, .6, .95, 1.0, n, c, 7.5)
    if i: arrow(ax, .1 + i * 1.15 - .2, 1.1, .1 + i * 1.15, 1.1)
f.savefig("../figures/fig_stagemap.png", dpi=170, bbox_inches="tight"); plt.close(f)

# 4. labeling idea
f, ax = plt.subplots(figsize=(9, 2.4)); ax.axis("off"); ax.set_xlim(0, 10); ax.set_ylim(0, 3)
ax.set_title("How a row gets its label (horizon = 24 hours)", fontsize=11, fontweight="bold", color=NAVY)
ax.annotate("", (9.6, 1.5), (.2, 1.5), arrowprops=dict(arrowstyle="-|>", color=NAVY, lw=1.5)); ax.text(9.6, 1.15, "time", fontsize=9)
ax.add_patch(plt.Rectangle((5.2, 1.3), 3.2, .4, fc="#F8CBAD", ec=NAVY)); ax.text(6.8, 1.85, "label = 1 (failure within 24 h)", ha="center", fontsize=9)
ax.add_patch(plt.Rectangle((.4, 1.3), 4.8, .4, fc="#E2F0E4", ec=NAVY)); ax.text(2.8, 1.85, "label = 0 (normal)", ha="center", fontsize=9)
ax.plot([8.4, 8.4], [.9, 2.2], color="red", lw=2); ax.text(8.4, .55, "failure starts", color="red", ha="center", fontsize=9)
ax.text(5.2, .55, "24 h before", ha="center", fontsize=9)
f.savefig("../figures/fig_labeling.png", dpi=170, bbox_inches="tight"); plt.close(f)

# 5. time split
f, ax = plt.subplots(figsize=(9, 1.8)); ax.axis("off"); ax.set_xlim(0, 10); ax.set_ylim(0, 2)
for x, w, col, t in [(.2, 6.0, "#DCE6F5", "TRAIN (first 70% of time)\nmodel learns here"), (6.2, 1.8, "#FFF2CC", "VALIDATION (15%)\nchoose model + threshold"), (8.0, 1.8, "#F8CBAD", "TEST (last 15%)\nfinal exam, used once")]:
    ax.add_patch(plt.Rectangle((x, .5), w, .9, fc=col, ec=NAVY)); ax.text(x + w / 2, .95, t, ha="center", va="center", fontsize=8.5)
ax.set_title("Split by time, never randomly", fontsize=11, fontweight="bold", color=NAVY)
f.savefig("../figures/fig_split.png", dpi=170, bbox_inches="tight"); plt.close(f)

# 6. result plots
te = pd.read_pickle("../data/test_scored.pkl"); pr = pd.read_pickle("../data/pr_curves.pkl")
m = json.load(open("../models/metrics.json"))
f, ax = plt.subplots(figsize=(6, 4.2))
for k, (p, r, _) in pr.items(): ax.plot(r, p, label=k)
rp, rr = ((te.rule & te.label).sum() / te.rule.sum()), ((te.rule & te.label).sum() / te.label.sum())
ax.scatter([rr], [rp], c="red", zorder=5, label="Rule (baseline)")
ax.scatter([m["recall"]], [m["precision"]], c="black", marker="*", s=140, zorder=5, label="Chosen threshold")
ax.set_xlabel("Recall (failures found)"); ax.set_ylabel("Precision (alerts that were right)"); ax.set_title("Precision-Recall curves (test period)")
ax.legend(); ax.grid(alpha=.3); f.tight_layout(); f.savefig("../figures/fig_pr.png", dpi=170); plt.close(f)

f, ax = plt.subplots(figsize=(4.6, 4))
ConfusionMatrixDisplay(confusion_matrix(te.label, te.pred), display_labels=["normal", "failure soon"]).plot(ax=ax, cmap="Blues", values_format="d", colorbar=False)
ax.set_title("Confusion matrix (test, chosen threshold)"); f.tight_layout(); f.savefig("../figures/fig_cm.png", dpi=170); plt.close(f)

imp = pd.read_csv("../models/importance.csv", index_col=0).iloc[:, 0].head(12)[::-1]
f, ax = plt.subplots(figsize=(6.2, 4)); ax.barh(imp.index, imp.values, color="#2E75B6"); ax.set_title("Top 12 features (permutation importance)")
f.tight_layout(); f.savefig("../figures/fig_importance.png", dpi=170); plt.close(f)

leads = pd.read_pickle("../data/leads.pkl")
f, ax = plt.subplots(figsize=(6, 3.6)); ax.hist(leads, bins=range(0, 26, 2), color="#548235", ec="white")
ax.set_xlabel("Warning time before the failure (hours)"); ax.set_ylabel("Number of failures"); ax.set_title("How early did the first alert come?")
f.tight_layout(); f.savefig("../figures/fig_lead.png", dpi=170); plt.close(f)

pos = te.label.mean(); tr = pd.read_pickle("../data/dataset.pkl")
f, ax = plt.subplots(figsize=(5, 3.2)); ax.bar(["normal", "failure soon"], [(tr.label == 0).sum(), (tr.label == 1).sum()], color=["#9DC3E6", "#F4B183"])
ax.set_title("Class imbalance: only %.1f%% of rows are positive" % (100 * tr.label.mean())); f.tight_layout(); f.savefig("../figures/fig_imbalance.png", dpi=170); plt.close(f)

# threshold trade-off
th = np.linspace(.05, .99, 60); P, R = [], []
for t in th:
    p = te.prob >= t; P.append(((p & (te.label == 1)).sum() / max(p.sum(), 1))); R.append(((p & (te.label == 1)).sum() / te.label.sum()))
f, ax = plt.subplots(figsize=(6, 3.8)); ax.plot(th, P, label="precision"); ax.plot(th, R, label="recall"); ax.axvline(m["threshold"], color="gray", ls="--", label="chosen")
ax.set_xlabel("alert threshold"); ax.legend(); ax.grid(alpha=.3); ax.set_title("Threshold trade-off (test)"); f.tight_layout(); f.savefig("../figures/fig_threshold.png", dpi=170); plt.close(f)
print("figures done")
