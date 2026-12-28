"""Pipeline pelatihan: Predicting Student Test Scores (Kaggle Playground S6E1).

Dijalankan per tahap (agar mudah diulang / dilanjutkan):
    python train.py --stage prep        # split data, preprocessing, EDA
    python train.py --stage xgb_tune    # hyperparameter tuning XGBoost (random search)
    python train.py --stage xgb_final   # training XGBoost final + early stopping
    python train.py --stage fnn         # training Feedforward Neural Network (Keras)
    python train.py --stage eval        # evaluasi, ensemble, confusion matrix, SHAP
    python train.py --stage all         # semua tahap berurutan
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import xgboost as xgb
from sklearn.linear_model import Ridge
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import train_test_split

from src.common import (
    FEATURES,
    GRADE_LABELS,
    NUMERIC,
    SEED,
    TARGET,
    build_preprocessor,
    group_contributions,
    to_grade,
)

ROOT = Path(__file__).parent
MODELS = ROOT / "models"
ASSETS = ROOT / "assets"
CACHE = ROOT / ".cache"
for d in (MODELS, ASSETS, CACHE):
    d.mkdir(exist_ok=True)

sns.set_theme(style="whitegrid", context="notebook")
PALETTE = {"xgb": "#2E86AB", "fnn": "#F18F01", "ens": "#3B8B5A", "base": "#9A9A9A"}


# --------------------------------------------------------------------------
# Utilitas
# --------------------------------------------------------------------------
def load_cache() -> dict:
    return dict(np.load(CACHE / "data.npz", allow_pickle=True))


def reg_metrics(y_true, y_pred) -> dict:
    y_pred = np.clip(y_pred, 0, 100)
    g_true, g_pred = to_grade(y_true), to_grade(y_pred)
    return {
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "R2": float(r2_score(y_true, y_pred)),
        "Accuracy": float(accuracy_score(g_true, g_pred)),
        "F1_macro": float(f1_score(g_true, g_pred, average="macro")),
        "F1_weighted": float(f1_score(g_true, g_pred, average="weighted")),
    }


def save_json(obj, path: Path) -> None:
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False))


def read_json(path: Path) -> dict:
    return json.loads(path.read_text())


# --------------------------------------------------------------------------
# Tahap 1: persiapan data + EDA
# --------------------------------------------------------------------------
def stage_prep(args) -> None:
    df = pd.read_csv(args.data)
    info = {
        "n_rows": int(len(df)),
        "n_columns": int(df.shape[1]),
        "n_features": len(FEATURES),
        "missing_values": int(df.isnull().sum().sum()),
        "duplicate_rows": int(df.drop(columns="id").duplicated().sum()),
        "target": TARGET,
        "target_mean": float(df[TARGET].mean()),
        "target_std": float(df[TARGET].std()),
    }

    X, y = df[FEATURES], df[TARGET].values
    X_trf, X_te, y_trf, y_te = train_test_split(X, y, test_size=0.2, random_state=SEED)
    X_tr, X_va, y_tr, y_va = train_test_split(X_trf, y_trf, test_size=0.1, random_state=SEED)
    info["split"] = {"train": len(X_tr), "validation": len(X_va), "test": len(X_te)}

    pre = build_preprocessor().fit(X_tr)  # fit hanya pada data latih (hindari data leakage)
    names = list(pre.get_feature_names_out())
    joblib.dump(pre, MODELS / "preprocessor.joblib")
    np.savez_compressed(
        CACHE / "data.npz",
        Xtr=pre.transform(X_tr).astype("float32"), ytr=y_tr,
        Xva=pre.transform(X_va).astype("float32"), yva=y_va,
        Xte=pre.transform(X_te).astype("float32"), yte=y_te,
        names=np.array(names),
    )
    info["processed_features"] = names
    save_json(info, MODELS / "dataset_info.json")

    # sampel demo untuk aplikasi: diambil HANYA dari data uji (tidak pernah dipakai melatih model)
    demo = X_te.assign(**{TARGET: y_te}).sample(5000, random_state=SEED)
    demo.insert(0, "id", df.loc[demo.index, "id"].values)
    demo.to_csv(ROOT / "data" / "sample_test_split.csv", index=False)

    # ---- EDA ----
    fig, ax = plt.subplots(figsize=(7, 4))
    sns.histplot(df[TARGET], bins=50, kde=True, color=PALETTE["xgb"], ax=ax)
    ax.set(title="Distribusi exam_score", xlabel="exam_score")
    fig.tight_layout(); fig.savefig(ASSETS / "eda_target_dist.png", dpi=140); plt.close(fig)

    num = df[NUMERIC + [TARGET]]
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(num.corr(), annot=True, fmt=".2f", cmap="RdBu_r", center=0, ax=ax)
    ax.set_title("Korelasi fitur numerik")
    fig.tight_layout(); fig.savefig(ASSETS / "eda_correlation.png", dpi=140); plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, col in zip(axes, ["study_method", "sleep_quality", "exam_difficulty"]):
        order = df.groupby(col)[TARGET].mean().sort_values().index
        sns.barplot(data=df, x=col, y=TARGET, order=order, color=PALETTE["xgb"], errorbar=None, ax=ax)
        ax.set(title=f"Rata-rata skor per {col}", ylabel="rata-rata exam_score")
        ax.tick_params(axis="x", rotation=20)
    fig.tight_layout(); fig.savefig(ASSETS / "eda_categorical.png", dpi=140); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.hexbin(df["study_hours"], df[TARGET], gridsize=45, cmap="viridis", mincnt=1)
    ax.set(title="study_hours vs exam_score", xlabel="study_hours", ylabel="exam_score")
    fig.tight_layout(); fig.savefig(ASSETS / "eda_study_hours.png", dpi=140); plt.close(fig)

    print(json.dumps(info, indent=2)[:600])


# --------------------------------------------------------------------------
# Tahap 2: tuning XGBoost (random search pada subsampel)
# --------------------------------------------------------------------------
def stage_xgb_tune(args) -> None:
    d = load_cache()
    rng = np.random.default_rng(SEED)
    idx = rng.choice(len(d["Xtr"]), size=min(args.tune_rows, len(d["Xtr"])), replace=False)
    Xs, ys = d["Xtr"][idx], d["ytr"][idx]

    space = {
        "max_depth": [4, 5, 6, 7, 8],
        "min_child_weight": [1, 3, 5, 10],
        "subsample": [0.7, 0.85, 1.0],
        "colsample_bytree": [0.6, 0.8, 1.0],
        "reg_lambda": [1, 3, 10],
    }
    results = []
    for i in range(args.tune_iter):
        params = {k: v[int(rng.integers(len(v)))] for k, v in space.items()}
        t0 = time.time()
        m = xgb.XGBRegressor(
            n_estimators=400, learning_rate=0.12, tree_method="hist",
            early_stopping_rounds=25, random_state=SEED, n_jobs=-1, **params,
        )
        m.fit(Xs, ys, eval_set=[(d["Xva"], d["yva"])], verbose=False)
        rmse = float(m.best_score)
        results.append({"params": params, "val_rmse": rmse, "best_iter": int(m.best_iteration), "sec": round(time.time() - t0, 1)})
        print(f"[{i + 1}/{args.tune_iter}] rmse={rmse:.4f} iters={m.best_iteration} {params} ({time.time() - t0:.0f}s)")
    results.sort(key=lambda r: r["val_rmse"])
    save_json({"search_space": space, "trials": results, "best": results[0]}, MODELS / "xgb_tuning.json")
    print("BEST:", results[0])


# --------------------------------------------------------------------------
# Tahap 3: XGBoost final
# --------------------------------------------------------------------------
def stage_xgb_final(args) -> None:
    d = load_cache()
    best = read_json(MODELS / "xgb_tuning.json")["best"]["params"]
    t0 = time.time()
    m = xgb.XGBRegressor(
        n_estimators=args.xgb_trees, learning_rate=args.xgb_lr, tree_method="hist",
        early_stopping_rounds=50, random_state=SEED, n_jobs=-1, **best,
    )
    m.fit(d["Xtr"], d["ytr"], eval_set=[(d["Xva"], d["yva"])], verbose=200)
    m.save_model(MODELS / "xgb_model.json")
    save_json(
        {"params": {**best, "learning_rate": args.xgb_lr}, "best_iteration": int(m.best_iteration),
         "val_rmse": float(m.best_score), "train_seconds": round(time.time() - t0, 1)},
        MODELS / "xgb_info.json",
    )
    print("val RMSE", m.best_score, "iters", m.best_iteration, f"{time.time() - t0:.0f}s")


# --------------------------------------------------------------------------
# Tahap 4: Feedforward Neural Network (Keras)
# --------------------------------------------------------------------------
def build_fnn(n_features: int):
    import keras
    from keras import layers

    model = keras.Sequential(
        [
            layers.Input((n_features,)),
            layers.Dense(256), layers.BatchNormalization(), layers.Activation("relu"), layers.Dropout(0.2),
            layers.Dense(128), layers.BatchNormalization(), layers.Activation("relu"), layers.Dropout(0.2),
            layers.Dense(64), layers.Activation("relu"),
            layers.Dense(1),
        ],
        name="fnn_exam_score",
    )
    model.compile(optimizer=keras.optimizers.Adam(1e-3), loss="mse", metrics=["mae"])
    return model


def stage_fnn(args) -> None:
    import keras

    keras.utils.set_random_seed(SEED)
    d = load_cache()
    model = build_fnn(d["Xtr"].shape[1])
    model.summary()
    cbs = [
        keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True, monitor="val_loss"),
        keras.callbacks.ReduceLROnPlateau(factor=0.5, patience=2, min_lr=1e-5, monitor="val_loss"),
    ]
    t0 = time.time()
    hist = model.fit(
        d["Xtr"], d["ytr"] / 100.0, validation_data=(d["Xva"], d["yva"] / 100.0),
        epochs=args.fnn_epochs, batch_size=args.fnn_batch, callbacks=cbs, verbose=2,
    )
    model.save(MODELS / "fnn_model.keras")
    h = {k: [float(x) for x in v] for k, v in hist.history.items()}
    save_json(
        {"history": h, "epochs_run": len(h["loss"]), "params": int(model.count_params()),
         "batch_size": args.fnn_batch, "train_seconds": round(time.time() - t0, 1)},
        MODELS / "fnn_info.json",
    )

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(h["loss"], label="train"); axes[0].plot(h["val_loss"], label="validation")
    axes[0].set(title="FNN – Loss (MSE, skala 0–1)", xlabel="epoch"); axes[0].legend()
    axes[1].plot(np.array(h["mae"]) * 100, label="train"); axes[1].plot(np.array(h["val_mae"]) * 100, label="validation")
    axes[1].set(title="FNN – MAE (poin skor)", xlabel="epoch"); axes[1].legend()
    fig.tight_layout(); fig.savefig(ASSETS / "fnn_training_history.png", dpi=140); plt.close(fig)
    print("epochs", len(h["loss"]), f"{time.time() - t0:.0f}s")


# --------------------------------------------------------------------------
# Tahap 5: evaluasi, ensemble, grafik, SHAP
# --------------------------------------------------------------------------
def stage_eval(args) -> None:
    import keras
    import shap

    d = load_cache()
    names = [str(n) for n in d["names"]]
    xgb_m = xgb.XGBRegressor(); xgb_m.load_model(MODELS / "xgb_model.json")
    fnn_m = keras.saving.load_model(MODELS / "fnn_model.keras")

    def predict_all(X):
        t0 = time.time(); p_x = xgb_m.predict(X); t_x = time.time() - t0
        t0 = time.time(); p_f = fnn_m.predict(X, batch_size=8192, verbose=0).ravel() * 100; t_f = time.time() - t0
        return p_x, p_f, t_x, t_f

    pv_x, pv_f, _, _ = predict_all(d["Xva"])
    weights = np.linspace(0, 1, 21)
    val_rmse = [np.sqrt(mean_squared_error(d["yva"], w * pv_x + (1 - w) * pv_f)) for w in weights]
    w_best = float(weights[int(np.argmin(val_rmse))])  # bobot dipilih di data validasi, bukan test

    pt_x, pt_f, t_x, t_f = predict_all(d["Xte"])
    pt_e = w_best * pt_x + (1 - w_best) * pt_f
    base = Ridge(alpha=1.0).fit(d["Xtr"], d["ytr"])
    pt_b = base.predict(d["Xte"])

    preds = {"Linear Regression (baseline)": pt_b, "XGBoost (tuned)": pt_x,
             "Feedforward NN (Keras)": pt_f, f"Ensemble (XGB {w_best:.2f} + FNN {1 - w_best:.2f})": pt_e}
    results = {k: reg_metrics(d["yte"], v) for k, v in preds.items()}
    keys = list(preds)
    reports = {k: classification_report(to_grade(d["yte"]), to_grade(np.clip(v, 0, 100)), labels=GRADE_LABELS,
                                        output_dict=True, zero_division=0) for k, v in preds.items()}
    save_json({
        "test_size": int(len(d["yte"])), "ensemble_weight_xgb": w_best,
        "inference_seconds_test": {"xgboost": round(t_x, 3), "fnn": round(t_f, 3)},
        "metrics": results, "classification_reports": reports,
    }, MODELS / "metrics.json")
    print(pd.DataFrame(results).T.round(4).to_string())

    # ---- grafik perbandingan metrik ----
    colors = [PALETTE["base"], PALETTE["xgb"], PALETTE["fnn"], PALETTE["ens"]]
    short = ["Baseline", "XGBoost", "FNN", "Ensemble"]
    fig, axes = plt.subplots(1, 4, figsize=(17, 4))
    for ax, m, title in zip(axes, ["RMSE", "MAE", "R2", "F1_macro"], ["RMSE ↓", "MAE ↓", "R² ↑", "F1-macro (kategori nilai) ↑"]):
        vals = [results[k][m] for k in keys]
        ax.bar(short, vals, color=colors)
        ax.set_title(title)
        for i, v in enumerate(vals):
            ax.text(i, v, f"{v:.3f}", ha="center", va="bottom", fontsize=9)
        if m in ("R2", "F1_macro"):
            ax.set_ylim(min(vals) * 0.95, 1.0 if m == "R2" else min(1.0, max(vals) * 1.05))
        ax.tick_params(axis="x", rotation=15)
    fig.tight_layout(); fig.savefig(ASSETS / "model_comparison.png", dpi=140); plt.close(fig)

    # ---- confusion matrix ----
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
    for ax, k, t in zip(axes, keys[1:], ["XGBoost", "Feedforward NN", "Ensemble"]):
        cm = confusion_matrix(to_grade(d["yte"]), to_grade(np.clip(preds[k], 0, 100)), labels=GRADE_LABELS, normalize="true")
        sns.heatmap(cm, annot=True, fmt=".2f", cmap="Blues", xticklabels=GRADE_LABELS, yticklabels=GRADE_LABELS, ax=ax, cbar=False)
        ax.set(title=f"Confusion matrix – {t}", xlabel="prediksi", ylabel="aktual")
    fig.tight_layout(); fig.savefig(ASSETS / "confusion_matrices.png", dpi=140); plt.close(fig)

    # ---- aktual vs prediksi + residual ----
    rng = np.random.default_rng(SEED)
    s = rng.choice(len(d["yte"]), 6000, replace=False)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    for ax, k, c, t in zip(axes[:2], keys[1:3], [PALETTE["xgb"], PALETTE["fnn"]], ["XGBoost", "Feedforward NN"]):
        ax.scatter(d["yte"][s], preds[k][s], s=4, alpha=0.35, color=c)
        ax.plot([20, 100], [20, 100], "k--", lw=1)
        ax.set(title=f"Aktual vs prediksi – {t}", xlabel="aktual", ylabel="prediksi")
    sns.histplot(d["yte"] - pt_x, bins=60, color=PALETTE["xgb"], label="XGBoost", alpha=.5, ax=axes[2])
    sns.histplot(d["yte"] - pt_f, bins=60, color=PALETTE["fnn"], label="FNN", alpha=.5, ax=axes[2])
    axes[2].set(title="Distribusi residual (aktual − prediksi)", xlabel="residual"); axes[2].legend()
    fig.tight_layout(); fig.savefig(ASSETS / "actual_vs_predicted.png", dpi=140); plt.close(fig)

    # ---- SHAP (TreeSHAP lewat xgboost pred_contribs) ----
    n = 20000
    ss = rng.choice(len(d["Xte"]), n, replace=False)
    contrib = xgb_m.get_booster().predict(xgb.DMatrix(d["Xte"][ss]), pred_contribs=True)
    shap_vals = contrib[:, :-1]
    plt.figure()
    shap.summary_plot(shap_vals[:4000], d["Xte"][ss][:4000], feature_names=names, show=False, max_display=14)
    plt.title("SHAP summary (XGBoost)")
    plt.tight_layout(); plt.savefig(ASSETS / "shap_summary.png", dpi=140, bbox_inches="tight"); plt.close()

    grouped = group_contributions(shap_vals, names).abs().mean().sort_values()
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.barh(grouped.index, grouped.values, color=PALETTE["xgb"])
    ax.set(title="Pentingnya fitur (mean |SHAP|, digabung per fitur asli)", xlabel="mean |SHAP| (poin skor)")
    fig.tight_layout(); fig.savefig(ASSETS / "shap_importance.png", dpi=140); plt.close(fig)
    save_json({k: float(v) for k, v in grouped.sort_values(ascending=False).items()}, MODELS / "shap_importance.json")
    print("selesai evaluasi; bobot ensemble XGB =", w_best)


STAGES = {"prep": stage_prep, "xgb_tune": stage_xgb_tune, "xgb_final": stage_xgb_final, "fnn": stage_fnn, "eval": stage_eval}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--stage", default="all", choices=[*STAGES, "all"])
    p.add_argument("--data", default=str(ROOT / "data" / "train.csv"))
    p.add_argument("--tune-rows", type=int, default=100_000)
    p.add_argument("--tune-iter", type=int, default=8)
    p.add_argument("--xgb-trees", type=int, default=1500)
    p.add_argument("--xgb-lr", type=float, default=0.06)
    p.add_argument("--fnn-epochs", type=int, default=30)
    p.add_argument("--fnn-batch", type=int, default=1024)
    args = p.parse_args()
    for name in (STAGES if args.stage == "all" else [args.stage]):
        print(f"\n===== {name} =====")
        STAGES[name](args)


if __name__ == "__main__":
    main()
