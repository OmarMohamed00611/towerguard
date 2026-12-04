# baseline.py - the "no machine learning" answer: fixed thresholds a technician would write.
# Every ML model must beat this, otherwise ML is not worth the effort.
import pandas as pd
from sklearn.metrics import precision_score, recall_score, f1_score
from features import build_dataset

df, feats = build_dataset()
t1 = df.timestamp.quantile(0.70)
train, test = df[df.timestamp <= t1], df[df.timestamp > df.timestamp.quantile(0.85)]

def rule(d, temp=40, loss=6, volt=52):
    return ((d.temperature_c > temp) | (d.packet_loss_pct > loss) | (d.battery_v < volt)).astype(int)

# try a few thresholds on TRAIN only (never tune on the test set!)
best = None
for temp in (38, 40, 42):
    for loss in (4, 6, 8):
        for volt in (51, 52, 53):
            f1 = f1_score(train.label, rule(train, temp, loss, volt))
            if best is None or f1 > best[0]: best = (f1, temp, loss, volt)
print("best rule on train: F1=%.3f temp>%d loss>%d volt<%d" % best)
p = rule(test, *best[1:])
print("TEST precision %.3f recall %.3f F1 %.3f" % (precision_score(test.label, p), recall_score(test.label, p), f1_score(test.label, p)))
