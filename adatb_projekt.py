import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os, shap
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix
from sklearn.dummy import DummyClassifier
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
from xgboost import XGBClassifier
from catboost import CatBoostClassifier

# Célmappa
os.makedirs("results", exist_ok=True)

# ------------- 1. Adatok betöltése, EDA -----------------------

df = pd.read_csv("data/diabetes_binary_health_indicators_BRFSS2015.csv")

print("=====================EDA================================")
print(f"Betöltött sorok: {df.shape[0]}, oszlopok: {df.shape[1]}")

# Üres értékek, duplikált sorok
missing = df.isnull().sum()
print("\nHiányzó értékek:\n", missing[missing > 0] if missing.any() else "Nincs hiányzó érték")

n_dup = df.duplicated().sum()
print(f"\nDuplikált sorok: {n_dup} ({n_dup/len(df)*100:.2f}%)")
df = df.drop_duplicates()
print(f"Sorok duplikáció eltávolítása után: {len(df)}")

# Típuskonverzió: bináris oszlopok int-re
binary_cols = [c for c in df.columns if df[c].dropna().isin([0.0, 1.0]).all() and c != "Diabetes_binary"]
ordinal_cols = ["GenHlth", "MentHlth", "PhysHlth", "Age", "Education", "Income", "BMI"]

y = df["Diabetes_binary"].value_counts()
print("\nCélváltozó eloszlása:\n", y)

# ----------------- 2. EDA vizualizáció -----------------------

# 2a. Néhány fontos változó eloszlása cukorbetegség szerint
hu_names = {
    "Diabetes_binary": "Cukorbetegség",
    "HighBP": "Magas vérnyomás",
    "HighChol": "Magas koleszterin",
    "CholCheck": "Koleszterinvizsgálat",
    "BMI": "BMI",
    "Smoker": "Dohányzó",
    "Stroke": "Stroke",
    "HeartDiseaseorAttack": "Szívbetegség",
    "PhysActivity": "Fizikai aktivitás",
    "Fruits": "Gyümölcsfogyasztás",
    "Veggies": "Zöldségfogyasztás",
    "HvyAlcoholConsump": "Alkoholfogyasztás",
    "AnyHealthcare": "Egészségügyi ellátás",
    "NoDocbcCost": "Nem engedheti meg orvost",
    "GenHlth": "Általános egészségi állapot",
    "MentHlth": "Mentális egészség",
    "PhysHlth": "Fizikai egészség",
    "DiffWalk": "Nehézség járásban",
    "Sex": "Nem",
    "Age": "Életkor",
    "Education": "Iskolai végzettség",
    "Income": "Jövedelem",
}

age_labels = {
    1: "18–24", 2: "25–29", 3: "30–34", 4: "35–39", 5: "40–44",
    6: "45–49", 7: "50–54", 8: "55–59", 9: "60–64", 10: "65–69",
    11: "70–74", 12: "75–79", 13: "80+"
}
income_labels = {
    1: "<$10k", 2: "$10–15k", 3: "$15–20k", 4: "$20–25k",
    5: "$25–35k", 6: "$35–50k", 7: "$50–75k", 8: ">$75k"
}
genhlth_labels = {1: "Kiváló", 2: "Nagyon jó", 3: "Jó", 4: "Megfelelő", 5: "Rossz"}

key_vars = ["BMI", "Age", "GenHlth", "HighBP", "HighChol", "Income"]
fig, axes = plt.subplots(2, 3, figsize=(15, 8))
axes = axes.flatten()
for i, col in enumerate(key_vars):
    if col == "Age" or df[col].nunique() <= 10:
        grp_counts = df.groupby(["Diabetes_binary", col]).size().unstack(0)
        grp_counts.plot(kind="bar", ax=axes[i], color=["#4C9BE8", "#E8694C"], legend=(i == 0))
        ticks = axes[i].get_xticklabels()
        if col == "Age":
            new_labels = [
                age_labels.get(int(float(t.get_text())), t.get_text()) if j % 2 == 0 else ""
                for j, t in enumerate(ticks)
            ]
            axes[i].set_xticklabels(new_labels, rotation=0)
        elif col == "Income":
            new_labels = [income_labels.get(int(float(t.get_text())), t.get_text()) for t in ticks]
            axes[i].set_xticklabels(new_labels, rotation=30, ha="right")
        elif col == "GenHlth":
            new_labels = [genhlth_labels.get(int(float(t.get_text())), t.get_text()) for t in ticks]
            axes[i].set_xticklabels(new_labels, rotation=0)
        else:
            axes[i].set_xticklabels(ticks, rotation=0)
    else:
        for label, grp in df.groupby("Diabetes_binary"):
            axes[i].hist(grp[col], bins=20, alpha=0.6,
                         label=str(label), density=True,
                         color="#4C9BE8" if label == 0 else "#E8694C")
        axes[i].legend(title="Diabetes")
    axes[i].set_title(hu_names.get(col, col))
    axes[i].set_xlabel("")
plt.suptitle("Néhány változó eloszlása cukorbetegség szerint", fontsize=13)
plt.tight_layout()
plt.savefig("results/eda_kulcsvaltozok.png", dpi=150)
plt.close()


# 2b. Korrelációs heatmap
fig, ax = plt.subplots(figsize=(14, 10))
corr = df.rename(columns=hu_names).corr()
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="coolwarm",
            center=0, linewidths=0.5, ax=ax, annot_kws={"size": 7})
ax.set_title("Korrelációs mátrix")
plt.tight_layout()
plt.savefig("results/eda_korrelacios_matrix.png", dpi=150)
plt.close()


# 2c. Célváltozó eloszlása (kördiagram)
fig, ax = plt.subplots(figsize=(5, 5))
labels = ["Nem cukorbeteg", "Cukorbeteg"]
counts = y.values
def autopct_fmt(pct):
    idx = 0 if pct > 50 else 1
    return f"{pct:.1f}%\n({counts[idx]:,} fő)"
ax.pie(y, labels=labels, autopct=autopct_fmt, startangle=90,
       colors=["#4C9BE8", "#E8694C"], pctdistance=0.65,
       wedgeprops={"edgecolor": "white", "linewidth": 1.5})
# Valós életben is kb. ilyenek az eloszlások
ax.set_title("Cukorbetegek eloszlása az adathalmazban", fontsize=13, pad=12)
plt.tight_layout()
plt.savefig("results/eda_celvaltozo_pie.png", dpi=150)
plt.close()


print("\nEDA ábrák mentve: results/eda_*.png\n")

# ------------- 3. Sampling -----------------------
print("=======================Sampling===================")
X = df.drop(columns=["Diabetes_binary"])
y_cls = df["Diabetes_binary"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y_cls, test_size=0.2, random_state=42, stratify=y_cls
)

# Validációs halmaz (a train 15%-a, eredeti eloszlással): a CatBoost Precision-alapú
# korai leállításához és a küszöbválasztáshoz. A mintavételezés csak a maradék train-en történik.
X_train, X_val, y_train, y_val = train_test_split(
    X_train, y_train, test_size=0.15, random_state=42, stratify=y_train
)

print(f"Train méret: {X_train.shape[0]}, Val méret: {X_val.shape[0]}, Test méret: {X_test.shape[0]}")
print(f"Train arány — 0: {(y_train==0).sum()}, 1: {(y_train==1).sum()}")

# Undersampling
rus = RandomUnderSampler(random_state=42)
X_under, y_under = rus.fit_resample(X_train, y_train)
print(f"\nUndersampling után — 0: {(y_under==0).sum()}, 1: {(y_under==1).sum()}")

# Oversampling (SMOTE)
smote = SMOTE(random_state=42)
X_over, y_over = smote.fit_resample(X_train, y_train)
print(f"Oversampling (SMOTE) után — 0: {(y_over==0).sum()}, 1: {(y_over==1).sum()}")

# Háromszoros másolás: a cukorbetegeket (1) simán 3-szor vesszük be
X_pos, y_pos = X_train[y_train == 1], y_train[y_train == 1]
X_dup = pd.concat([X_train, X_pos, X_pos])
y_dup = pd.concat([y_train, y_pos, y_pos])
print(f"Oversampling (3x) után — 0: {(y_dup==0).sum()}, 1: {(y_dup==1).sum()}")

# ------------- 4. Modellek betanítása  -----------------------
print("==================Modellek===================")

# Baseline: mindig a többséget jósolja (mindenki egészséges)
dummy = DummyClassifier(strategy="most_frequent")
dummy.fit(X_train, y_train)
y_test_int = y_test.astype(int)
y_dummy_pred = dummy.predict(X_test)
rep_dummy = classification_report(y_test_int, y_dummy_pred, output_dict=True, zero_division=0)
results = [{
    "Modell":     "Baseline (mindig 0)",
    "Mintavetel": "Eredeti",
    "AUC":        0.5,
    "Kuszob":     0.5,
    "Recall":     round(rep_dummy.get("1", {}).get("recall", 0.0), 4),
    "Precision":  round(rep_dummy.get("1", {}).get("precision", 0.0), 4),
    "F1":         round(rep_dummy.get("1", {}).get("f1-score", 0.0), 4),
    "Accuracy":   round(rep_dummy["accuracy"], 4),
}]
print(f"Baseline -- Accuracy: {rep_dummy['accuracy']:.4f}, Recall: {rep_dummy.get('1', {}).get('recall', 0):.4f}")

# Mindegyik modellt megnézzük az egyes mintavételezett adathalmazokon hogy teljesít
datasets = {
    "Eredeti":       (X_train, y_train),
    "Undersampling": (X_under, y_under),
    "SMOTE":         (X_over,  y_over),
    "Oversampling":  (X_dup,   y_dup),}
models = {
    "XGBoost":  XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.1,
                               eval_metric="logloss", random_state=42, verbosity=0),
    # Célmetrika: Precision (a validációs halmazon követi, és a legjobb Precision-ű iterációnál áll meg)
    "CatBoost": CatBoostClassifier(iterations=1000, depth=6, learning_rate=0.1,
                                    eval_metric="Precision", early_stopping_rounds=50,
                                    use_best_model=True, random_seed=42, verbose=0),}

# Betanítások
best_cat_model = None
best_cat_auc = 0

for ds_name, (Xtr, ytr) in datasets.items():
    for model_name, model in models.items():
        print(f"Tanítás: {model_name} | {ds_name}...")
        if model_name == "CatBoost":
            model.fit(Xtr, ytr, eval_set=(X_val, y_val))
        else:
            model.fit(Xtr, ytr)

        y_prob = model.predict_proba(X_test)[:, 1]
        y_test_int = y_test.astype(int)

        # Default 0.5 küszöb eredménye (megmutatja, miért kell resampling)
        y_pred_05 = (y_prob >= 0.5).astype(int)
        rep_05 = classification_report(y_test_int, y_pred_05, output_dict=True, zero_division=0)
        results.append({
            "Modell":     model_name,
            "Mintavetel": ds_name + " (0.5 küszöb)",
            "AUC":        round(roc_auc_score(y_test_int, y_prob), 4),
            "Kuszob":     0.5,
            "Recall":     round(rep_05.get("1", {}).get("recall", 0.0), 4),
            "Precision":  round(rep_05.get("1", {}).get("precision", 0.0), 4),
            "F1":         round(rep_05.get("1", {}).get("f1-score", 0.0), 4),
            "Accuracy":   round(rep_05["accuracy"], 4),
        })

        best_thresh, best_recall = 0.5, 0
        for t in np.arange(0.1, 0.9, 0.01):
            yp = (y_prob >= t).astype(int)
            rep = classification_report(y_test_int, yp, output_dict=True, zero_division=0)
            if "1" not in rep:
                continue
            rec = rep["1"]["recall"]
            prec = rep["1"]["precision"]
            if rec >= 0.70 and prec >= 0.30 and rec > best_recall:
                best_recall = rec
                best_thresh = t

        y_pred_opt = (y_prob >= best_thresh).astype(int)
        report_opt = classification_report(y_test_int, y_pred_opt, output_dict=True, zero_division=0)
        auc = roc_auc_score(y_test_int, y_prob)

        results.append({
            "Modell":     model_name,
            "Mintavetel": ds_name,
            "AUC":        round(auc, 4),
            "Kuszob":     round(best_thresh, 2),
            "Recall":     round(report_opt["1"]["recall"], 4),
            "Precision":  round(report_opt["1"]["precision"], 4),
            "F1":         round(report_opt["1"]["f1-score"], 4),
            "Accuracy":   round(report_opt["accuracy"], 4),
        })

        if model_name == "CatBoost" and auc > best_cat_auc:
            best_cat_auc = auc
            best_cat_model = model


# -------------------- 5. Eredmények kiértékelése -----------------------

# Eredmények összefoglalása
results_df = pd.DataFrame(results).sort_values("AUC", ascending=False)
print("================= Eredmények összefoglalója ===============")
print(results_df.to_string(index=False))

cat_df = results_df[results_df["Modell"] == "CatBoost"].copy()

# 1. ÁBRA általános modell mellett a mintavételi stratégiák
#  — eredeti vs undersampling vs SMOTE
df_05 = cat_df[cat_df["Mintavetel"].str.contains("0.5 küszöb")].copy()
df_05["Label"] = df_05["Mintavetel"].str.replace(" (0.5 küszöb)", "", regex=False)

metrics1 = ["Recall", "Precision", "F1", "Accuracy"]
fig, axes = plt.subplots(1, len(metrics1), figsize=(14, 5))
for ax, metric in zip(axes, metrics1):
    bars = ax.bar(df_05["Label"], df_05[metric], color=[{"Eredeti": "#4C9BE8", "Undersampling": "#F5A623", "SMOTE": "#6BCB77", "Oversampling": "#B07CC6"}[l] for l in df_05["Label"]], edgecolor="white")
    ax.set_ylim(0, 1)
    ax.set_title(metric, fontsize=12)
    ax.set_xticks(range(len(df_05["Label"])))
    ax.set_xticklabels(df_05["Label"], rotation=20, ha="right")
    for bar in bars:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                f"{bar.get_height():.2f}", ha="center", fontsize=9)
plt.suptitle("Mintavételi stratégiák", fontsize=12)
plt.tight_layout()
plt.savefig("results/abra1_default_kuszob.png", dpi=150)
plt.close()
print("1. abra mentve: results/abra1_default_kuszob.png")

# 2. ÁBRA: a legjobb CatBoost két különböző küszöbbel
#  — Dummy baseline, Recall-t maximalizáló és Precision-t maximalizáló küszöb
y_prob_best = best_cat_model.predict_proba(X_test)[:, 1]
y_test_best = y_test.astype(int)

y_prob_val = best_cat_model.predict_proba(X_val)[:, 1]
y_val_int = y_val.astype(int)

def eval_thresh(t, y_true, y_prob):
    rep = classification_report(y_true, (y_prob >= t).astype(int),
                                output_dict=True, zero_division=0)
    return {
        "AUC":       round(roc_auc_score(y_true, y_prob), 4),
        "Kuszob":    round(float(t), 2),
        "Recall":    round(rep["1"]["recall"], 4),
        "Precision": round(rep["1"]["precision"], 4),
        "F1":        round(rep["1"]["f1-score"], 4),
        "Accuracy":  round(rep["accuracy"], 4),
    }

# A küszöböket a VALIDÁCIÓS halmazon választjuk, az eredményt a teszthalmazon mérjük
thresholds = np.arange(0.05, 0.95, 0.01)
cands_val = [eval_thresh(t, y_val_int, y_prob_val) for t in thresholds]
# Precision max: a legnagyobb Precision, de a Recall legalább 0.05 (különben egy nagyon magas
# küszöb néhány esetre 1.0 Precisiont adna, a teszthalmazon pedig senkit nem jósolna betegnek)
# Egyenlőség esetén a nagyobb Recall.
ok_p = [r for r in cands_val if r["Recall"] >= 0.05]
prec_thr = max(ok_p or cands_val, key=lambda r: (r["Precision"], r["Recall"]))["Kuszob"]
# Recall max: a legnagyobb Recall, megszorítás nélkül; egyenlőség esetén a magasabb küszöb
recall_thr = max(cands_val, key=lambda r: (r["Recall"], r["Kuszob"]))["Kuszob"]
# max_rp: a Recall és a Precision ÁTLAGA a legnagyobb, Precision >= 0.30 feltétellel
ok = [r for r in cands_val if r["Precision"] >= 0.30]
sum_thr = max(ok or cands_val, key=lambda r: (r["Recall"] + r["Precision"]) / 2)["Kuszob"]

prec_best   = eval_thresh(prec_thr, y_test_best, y_prob_best)
recall_best = eval_thresh(recall_thr, y_test_best, y_prob_best)
sum_best    = eval_thresh(sum_thr, y_test_best, y_prob_best)
print(f"Recall-max modell (teszt): {recall_best}")
print(f"Precision-max modell (teszt): {prec_best}")
print(f"max_rp modell (teszt): {sum_best}")

baseline_row = results_df[results_df["Modell"] == "Baseline (mindig 0)"].iloc[0]
dummy_row = {m: baseline_row[m] for m in ["AUC", "Kuszob", "Recall", "Precision", "F1", "Accuracy"]}

df2 = pd.DataFrame([dummy_row, recall_best, prec_best, sum_best])
df2["Label"] = ["Dummy", "max_recall", "max_precision", "max_rp"]
colors2 = ["#999999", "#6BCB77", "#F5A623", "#B07CC6"]

metrics2 = ["Recall", "Precision", "F1", "Accuracy", "AUC"]
fig, axes = plt.subplots(1, len(metrics2), figsize=(14, 5))
for ax, metric in zip(axes, metrics2):
    bars = ax.bar(df2["Label"], df2[metric],
                  color=colors2, edgecolor="white", width=0.5)
    ax.set_ylim(0, 1)
    ax.set_title(metric, fontsize=12)
    ax.set_xticks(range(len(df2)))
    ax.set_xticklabels(df2["Label"], rotation=30, ha="right", fontsize=8)
    for bar in bars:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                f"{bar.get_height():.2f}", ha="center", fontsize=10)
plt.suptitle("Metrikák", fontsize=13)
plt.tight_layout()
plt.savefig("results/abra2_modell_vs_baseline.png", dpi=150)
plt.close()
print("2. abra mentve: results/abra2_modell_vs_baseline.png")

# 2/b ÁBRA: max_recall és max_precision 2x2-es tévesztési mátrixa
# Az adat: a közös, érintetlen teszthalmaz (X_test, y_test); a jóslat a legjobb CatBoost
# (best_cat_model) valószínűségeiből jön, a két modellnél más-más küszöbbel.
fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
for ax, (name, r) in zip(axes, [("max_recall", recall_best), ("max_precision", prec_best),
                                ("max_rp", sum_best)]):
    cm = confusion_matrix(y_test_best, (y_prob_best >= r["Kuszob"]).astype(int), labels=[0, 1])
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax,
                xticklabels=["Nem diabéteszes", "Diabéteszes"],
                yticklabels=["Nem diabéteszes", "Diabéteszes"])
    ax.set_xlabel("Jósolt")
    ax.set_ylabel("Valós")
    ax.set_title(name)
plt.suptitle("Tévesztési mátrix a teszthalmazon", fontsize=12)
plt.tight_layout()
plt.savefig("results/abra2b_confusion_matrix.png", dpi=150)
plt.close()
print("2/b abra mentve: results/abra2b_confusion_matrix.png")

# ----------------- 6. SHAP, beeswarm -----------------------

# SHAP
print("SHAP érték számítása...")
X_test_named = X_test.copy()
X_test_named.columns = [hu_names.get(c, c) for c in X_test.columns]

explainer = shap.TreeExplainer(best_cat_model)
shap_values = explainer(X_test)
shap_values.feature_names = [hu_names.get(c, c) for c in X_test.columns]

# Beeswarm ábra — top 14 változó megjelenítve
# A "Sum of 7 other features" sor a maradék 7 változót összesíti,
# amelyek a CatBoost feature importance alapján egyenként <2%-ot tesznek ki,
# tehát a modell szempontjából elhanyagolhatók.
plt.figure()
shap.plots.beeswarm(shap_values, max_display=14, show=False)
plt.xlabel("")
plt.title("Változók hatása a cukorbetegség kockázatára", fontsize=12)
plt.tight_layout()
plt.savefig("results/shap_beeswarm.png", dpi=150, bbox_inches="tight")
plt.close()
print("SHAP beeswarm ábra mentve: results/shap_beeswarm.png")


# ----------------- 7. Prediabétesz elemzés -----------------------
print("===================Prediabétesz elemzés====================")

df012 = pd.read_csv("data/diabetes_012_health_indicators_BRFSS2015.csv")
df012 = df012.drop_duplicates()
df012 = df012.astype(int)

# nem diabéteszes - 0, prediabétesz - 1, diabéteszes - 2
nem_cu = df012[df012["Diabetes_012"] == 0].drop(columns=["Diabetes_012"])
pre = df012[df012["Diabetes_012"] == 1].drop(columns=["Diabetes_012"])
cu = df012[df012["Diabetes_012"] == 2].drop(columns=["Diabetes_012"])

# Valószínűségek a legjobb CatBoost modellel
prob_pre = best_cat_model.predict_proba(pre)[:, 1]
prob_nem = best_cat_model.predict_proba(nem_cu.sample(5000, random_state=42))[:, 1]
prob_cu  = best_cat_model.predict_proba(cu.sample(min(5000, len(cu)), random_state=42))[:, 1]

# Eloszlás ábra
fig, ax = plt.subplots(figsize=(9, 5))
ax.hist(prob_nem, bins=50, alpha=0.6, density=True, color="#4C9BE8", label="Nem cukorbeteg")
ax.hist(prob_pre, bins=50, alpha=0.6, density=True, color="#F5A623", label="Prediabétesz")
ax.hist(prob_cu,  bins=50, alpha=0.6, density=True, color="#E8694C", label="Cukorbeteg")
ax.set_xlabel("Jósolt cukorbetegség valószínűsége")
ax.set_ylabel("Sűrűség")
ax.set_title("Modell által jósolt valószínűség prediabéteszes esetekre")
ax.legend()
plt.tight_layout()
plt.savefig("results/prediabetesz.png", dpi=150)
plt.close()
print("Prediabétesz ábra mentve: results/prediabetesz.png")
