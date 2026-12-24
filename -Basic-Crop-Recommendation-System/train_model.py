"""
train_model.py - trains the crop model from data/district_crop.csv   (run:  python train_model.py)

Data  : 34,903 rows (district x season x year). Columns: state, district, season, year,
        N, P, K, temperature, humidity, ph, rainfall (season total, mm), label (main crop).
Output: model/model.pkl, model/scaler.pkl      -> crop classifier (Random Forest)
        model/district_index.pkl               -> state baselines, crop climate profiles, district history
        results/metrics.json                   -> accuracy on districts the model never saw
"""
import os, json, pickle
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.preprocessing import StandardScaler

BASE = os.path.dirname(os.path.abspath(__file__))
FEATURES = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]
MIN_ROWS = 50                                    # crops with fewer rows are too rare to learn
df = pd.read_csv(os.path.join(BASE, "data", "district_crop.csv"))
counts = df.label.value_counts()
keep = counts[counts >= MIN_ROWS].index
d = df[df.label.isin(keep)].reset_index(drop=True)
print(f"rows {len(df)} -> {len(d)} after keeping {len(keep)} crops with >= {MIN_ROWS} rows")

def forest(): return RandomForestClassifier(n_estimators=100, min_samples_leaf=5, class_weight="balanced_subsample", random_state=42, n_jobs=-1)

# ---- honest test: hold out whole DISTRICTS (the model never sees them) ----
groups = d.state + "|" + d.district
tr, te = next(GroupShuffleSplit(1, test_size=0.25, random_state=42).split(d, groups=groups))
sc = StandardScaler().fit(d.loc[tr, FEATURES]); m = forest().fit(sc.transform(d.loc[tr, FEATURES]), d.label[tr])
P = m.predict_proba(sc.transform(d.loc[te, FEATURES])); y = d.label[te].values
top1 = float(np.mean(m.classes_[P.argmax(1)] == y))
top3 = float(np.mean([yy in m.classes_[np.argsort(-p)[:3]] for yy, p in zip(y, P)]))
a, b = train_test_split(d, test_size=0.25, random_state=42)
s2 = StandardScaler().fit(a[FEATURES]); m2 = forest().fit(s2.transform(a[FEATURES]), a.label)
rand_acc = float(np.mean(m2.predict(s2.transform(b[FEATURES])) == b.label))
# same test WITHOUT N, P, K (only temperature, humidity, pH, rainfall) = how much comes from real climate/soil signal
F4 = ["temperature", "humidity", "ph", "rainfall"]
m4 = forest().fit(d.loc[tr, F4], d.label[tr]); P4 = m4.predict_proba(d.loc[te, F4])
top1_4 = float(np.mean(m4.classes_[P4.argmax(1)] == y)); top3_4 = float(np.mean([yy in m4.classes_[np.argsort(-p)[:3]] for yy, p in zip(y, P4)]))
os.makedirs(os.path.join(BASE, "results"), exist_ok=True)
metrics = {"rows": len(d), "crops": int(len(keep)), "unseen_district_top1": round(top1, 4), "unseen_district_top3": round(top3, 4),
           "random_split_top1_inflated": round(rand_acc, 4), "without_NPK_unseen_top1": round(top1_4, 4), "without_NPK_unseen_top3": round(top3_4, 4), "test_rows": int(len(te))}
json.dump(metrics, open(os.path.join(BASE, "results", "metrics.json"), "w"), indent=1); print(metrics)

# ---- final model on all rows ----
scaler = StandardScaler().fit(d[FEATURES].values); model = forest().fit(scaler.transform(d[FEATURES].values), d.label)
os.makedirs(os.path.join(BASE, "model"), exist_ok=True)
pickle.dump(model, open(os.path.join(BASE, "model", "model.pkl"), "wb"), protocol=4)
pickle.dump(scaler, open(os.path.join(BASE, "model", "scaler.pkl"), "wb"), protocol=4)

# ---- index used by the web app to rank districts ----
r = lambda v: round(float(v), 2)
base = {s: {f: r(g[f].mean()) for f in FEATURES} for s, g in df.groupby("state")}
base["All India"] = {f: r(df[f].mean()) for f in FEATURES}
prof = {}
for crop, g in d.groupby("label"):
    prof[crop] = {"temperature": (g.temperature.mean(), max(g.temperature.std(), 2.0)), "humidity": (g.humidity.mean(), max(g.humidity.std(), 5.0)),
                  "ph": (g.ph.mean(), max(g.ph.std(), 0.3)), "rainfall": (np.log1p(g.rainfall).mean(), max(np.log1p(g.rainfall).std(), 0.3))}
dist = {}
for (s, dn), g in d.groupby(["state", "district"]):
    cc = g.label.value_counts()
    dist[(s, dn)] = {"n": len(g), "temperature": r(g.temperature.mean()), "humidity": r(g.humidity.mean()), "ph": r(g.ph.mean()), "rainfall": r(g.rainfall.mean()),
                     "crops": cc.to_dict(), "season": {c: g[g.label == c].season.mode().iat[0] for c in cc.index}}
idx = {"features": FEATURES, "crops": sorted(keep), "state_baseline": base, "crop_profile": prof, "dist": dist, "metrics": metrics}
pickle.dump(idx, open(os.path.join(BASE, "model", "district_index.pkl"), "wb"), protocol=4)
print("saved model, scaler, district_index;", len(dist), "districts;", len(base) - 1, "states")
