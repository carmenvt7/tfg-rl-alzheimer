from pathlib import Path

import pandas as pd
import numpy as np
from sklearn.metrics import roc_auc_score
from xgboost import XGBClassifier

# Rutas a los splits ya generados
BASE = Path(__file__).resolve().parents[1] / "data" / "splits"
train = pd.read_csv(f"{BASE}/cohort_a_train.csv")
test  = pd.read_csv(f"{BASE}/cohort_a_test.csv")

# Features del óptimo Pareto: cognitive (limpio, sin CDRSB ni FAQ) + MRI + Amyloid-PET + demos
FEATURES = [
    # cognitive (8 limpias)
    "MMSE", "ADAS11", "ADAS13", "RAVLT_immediate",
    "RAVLT_learning", "RAVLT_forgetting", "RAVLT_perc_forgetting", "MOCA",
    # MRI (7)
    "Ventricles", "Hippocampus", "WholeBrain", "Entorhinal",
    "Fusiform", "MidTemp", "ICV",
    # Amyloid-PET (1)
    "AV45",
    # demográficas (siempre)
    "AGE", "PTGENDER", "PTEDUCAT",
]
LABEL = "DX3_int"   # ajusta si tu columna se llama distinto

X_tr, y_tr = train[FEATURES], train[LABEL]
X_te, y_te = test[FEATURES],  test[LABEL]

model = XGBClassifier(
    n_estimators=200, max_depth=4, learning_rate=0.05,
    objective="multi:softprob", num_class=3, random_state=42,
)
model.fit(X_tr, y_tr)
y_proba = model.predict_proba(X_te)

def auc_bootstrap(y_true, proba, subjects, n_boot=1000, seed=42):
    rng = np.random.default_rng(seed)
    aucs = []
    unique = subjects.unique()
    for _ in range(n_boot):
        boot = rng.choice(unique, size=len(unique), replace=True)
        idx = subjects.isin(boot).values
        yt = y_true.values[idx]
        pr = proba[idx]
        if len(np.unique(yt)) < 3:    # el bootstrap necesita las 3 clases
            continue
        try:
            aucs.append(roc_auc_score(yt, pr, multi_class="ovr", average="macro"))
        except ValueError:
            continue
    return np.mean(aucs), np.percentile(aucs, 2.5), np.percentile(aucs, 97.5)

# Medianas de edad y educación se calculan SOBRE EL TRAIN (no sobre el test)
age_med  = train["AGE"].median()
educ_med = train["PTEDUCAT"].median()

subgroups = [
    ("Sexo",      "Mujeres",        test["PTGENDER"] == 0),
    ("Sexo",      "Hombres",        test["PTGENDER"] == 1),
    ("Edad",      f"<= {age_med:.0f}",  test["AGE"] <= age_med),
    ("Edad",      f"> {age_med:.0f}",   test["AGE"] >  age_med),
    ("APOE4",     "No portadores",  test["APOE4"] == 0),
    ("APOE4",     "Portadores",     test["APOE4"] >= 1),
    ("Educación", f"<= {educ_med:.0f}", test["PTEDUCAT"] <= educ_med),
    ("Educación", f"> {educ_med:.0f}",  test["PTEDUCAT"] >  educ_med),
]

print(f"{'Subgrupo':<24} {'n':>4} {'NC/MCI/AD':>12} {'AUC':>6} {'IC 95%':>18}")
print("-" * 72)
for grupo, etiqueta, mask in subgroups:
    n = int(mask.sum())
    cls = test.loc[mask, LABEL].value_counts().to_dict()
    nc, mci, ad = cls.get(0, 0), cls.get(1, 0), cls.get(2, 0)
    mean, lo, hi = auc_bootstrap(y_te[mask], y_proba[mask.values],
                                  test.loc[mask, "RID"])
    print(f"{grupo+' - '+etiqueta:<24} {n:>4} {f'{nc}/{mci}/{ad}':>12} "
          f"{mean:>6.3f}  [{lo:.3f}, {hi:.3f}]")
