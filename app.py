"""Aplikasi web Streamlit – Prediksi Nilai Ujian Mahasiswa (XGBoost vs Feedforward NN + XAI SHAP)."""
from __future__ import annotations

import io
import json
import os
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import xgboost as xgb

from src.common import (
    CHOICES,
    FEATURES,
    GRADE_LABELS,
    GRADE_RANGES,
    NUMERIC,
    group_contributions,
    to_grade,
)

ROOT = Path(__file__).parent
MODELS, ASSETS, DATA = ROOT / "models", ROOT / "assets", ROOT / "data"
MODEL_OPTIONS = ["XGBoost", "Feedforward NN", "Ensemble"]
GRADE_COLORS = {"E": "#e45756", "D": "#f58518", "C": "#eeca3b", "B": "#72b7b2", "A": "#54a24b"}
FEATURE_LABEL = {
    "age": "Usia", "study_hours": "Jam belajar/hari", "class_attendance": "Kehadiran kelas (%)",
    "sleep_hours": "Jam tidur/hari", "sleep_quality": "Kualitas tidur", "facility_rating": "Fasilitas belajar",
    "exam_difficulty": "Kesulitan ujian", "internet_access": "Akses internet", "gender": "Gender",
    "course": "Program studi", "study_method": "Metode belajar",
}

st.set_page_config(page_title="Student Score Predictor", page_icon="🎓", layout="wide")

st.markdown(
    """
    <style>
    .hero {background: linear-gradient(120deg,#1f3b73 0%,#2E86AB 60%,#3B8B5A 100%); color:#fff;
           padding:1.6rem 1.8rem; border-radius:16px; margin-bottom:1rem;}
    .hero h1 {margin:0; font-size:2rem; color:#fff;}
    .hero p {margin:.3rem 0 0; opacity:.92;}
    .grade-badge {display:inline-block; padding:.35rem 1.1rem; border-radius:999px; color:#fff;
                  font-weight:700; font-size:1.4rem;}
    .card {border:1px solid rgba(128,128,128,.25); border-radius:14px; padding:1rem 1.2rem;}
    @media (max-width: 640px) {.hero h1 {font-size:1.4rem;}}
    </style>
    """,
    unsafe_allow_html=True,
)


# --------------------------------------------------------------------------
# Memuat aset (di-cache)
# --------------------------------------------------------------------------
@st.cache_resource(show_spinner="Memuat model…")
def load_assets() -> dict:
    a: dict = {
        "pre": joblib.load(MODELS / "preprocessor.joblib"),
        "xgb": xgb.XGBRegressor(),
        "metrics": json.loads((MODELS / "metrics.json").read_text()),
        "info": json.loads((MODELS / "dataset_info.json").read_text()),
        "xgb_info": json.loads((MODELS / "xgb_info.json").read_text()),
        "fnn_info": json.loads((MODELS / "fnn_info.json").read_text()),
        "fnn": None,
    }
    a["xgb"].load_model(MODELS / "xgb_model.json")
    try:
        import keras

        a["fnn"] = keras.saving.load_model(MODELS / "fnn_model.keras", compile=False)
    except Exception as exc:  # TensorFlow/Keras tidak tersedia -> aplikasi tetap jalan dengan XGBoost
        a["fnn_error"] = str(exc)
    a["names"] = list(a["pre"].get_feature_names_out())
    a["w"] = float(a["metrics"]["ensemble_weight_xgb"])
    return a


A = load_assets()
AVAILABLE = MODEL_OPTIONS if A["fnn"] is not None else ["XGBoost"]


def predict(df: pd.DataFrame) -> dict[str, np.ndarray]:
    """Prediksi skor (0-100) dari semua model yang tersedia."""
    X = A["pre"].transform(df[FEATURES]).astype("float32")
    out = {"XGBoost": A["xgb"].predict(X)}
    if A["fnn"] is not None:
        out["Feedforward NN"] = A["fnn"].predict(X, batch_size=4096, verbose=0).ravel() * 100
        out["Ensemble"] = A["w"] * out["XGBoost"] + (1 - A["w"]) * out["Feedforward NN"]
    return {k: np.clip(v, 0, 100) for k, v in out.items()}


def shap_contributions(df_row: pd.DataFrame) -> tuple[pd.Series, float]:
    """TreeSHAP (xgboost pred_contribs) untuk satu baris, digabung per fitur asli."""
    X = A["pre"].transform(df_row[FEATURES]).astype("float32")
    c = A["xgb"].get_booster().predict(xgb.DMatrix(X), pred_contribs=True)
    grouped = group_contributions(c[:, :-1], A["names"]).iloc[0]
    return grouped, float(c[0, -1])


# --------------------------------------------------------------------------
# State & preset input
# --------------------------------------------------------------------------
PRESETS = {
    "Mahasiswa rajin": dict(age=20, study_hours=6.5, class_attendance=92.0, sleep_hours=7.5, sleep_quality="good",
                            facility_rating="high", exam_difficulty="moderate", internet_access="yes",
                            gender="female", course="b.tech", study_method="coaching"),
    "Rata-rata": dict(age=21, study_hours=4.0, class_attendance=72.0, sleep_hours=7.0, sleep_quality="average",
                      facility_rating="medium", exam_difficulty="moderate", internet_access="yes",
                      gender="male", course="b.sc", study_method="self-study"),
    "Kurang tidur & jarang hadir": dict(age=22, study_hours=1.5, class_attendance=50.0, sleep_hours=4.5,
                                        sleep_quality="poor", facility_rating="low", exam_difficulty="hard",
                                        internet_access="no", gender="other", course="ba", study_method="online videos"),
}
for k, v in PRESETS["Rata-rata"].items():
    st.session_state.setdefault(k, v)


def apply_preset(name: str) -> None:
    for k, v in PRESETS[name].items():
        st.session_state[k] = v


# --------------------------------------------------------------------------
# Header
# --------------------------------------------------------------------------
st.markdown(
    """<div class="hero"><h1>🎓 Student Score Predictor</h1>
    <p>Prediksi nilai ujian mahasiswa dari kebiasaan belajar &amp; gaya hidup — XGBoost vs Feedforward Neural Network,
    dilengkapi penjelasan prediksi (Explainable AI / SHAP).</p></div>""",
    unsafe_allow_html=True,
)
if A["fnn"] is None:
    st.warning("TensorFlow/Keras tidak tersedia di lingkungan ini, jadi hanya model XGBoost yang aktif.")

tab_pred, tab_batch, tab_cmp, tab_eda, tab_about = st.tabs(
    ["🎯 Prediksi", "📂 Prediksi Batch", "📊 Perbandingan Model", "🔍 Eksplorasi & XAI", "ℹ️ Tentang"]
)

# ==========================================================================
# TAB 1 – PREDIKSI TUNGGAL
# ==========================================================================
with tab_pred:
    left, right = st.columns([1, 1.25], gap="large")

    with left:
        st.subheader("Masukkan profil mahasiswa")
        pc = st.columns(len(PRESETS))
        for col, name in zip(pc, PRESETS):
            col.button(name, on_click=apply_preset, args=(name,), width="stretch")

        c1, c2 = st.columns(2)
        c1.slider("Usia", 17, 24, key="age")
        c2.slider("Jam belajar per hari", 0.0, 8.0, step=0.1, key="study_hours")
        c1.slider("Kehadiran kelas (%)", 40.0, 100.0, step=0.5, key="class_attendance")
        c2.slider("Jam tidur per hari", 4.0, 10.0, step=0.1, key="sleep_hours")
        c1.selectbox("Kualitas tidur", CHOICES["sleep_quality"], key="sleep_quality")
        c2.selectbox("Fasilitas belajar", CHOICES["facility_rating"], key="facility_rating")
        c1.selectbox("Tingkat kesulitan ujian", CHOICES["exam_difficulty"], key="exam_difficulty")
        c2.selectbox("Akses internet", CHOICES["internet_access"], key="internet_access")
        c1.selectbox("Gender", CHOICES["gender"], key="gender")
        c2.selectbox("Program studi", CHOICES["course"], key="course")
        st.selectbox("Metode belajar", CHOICES["study_method"], key="study_method")
        model_name = st.radio("Model untuk ditampilkan", AVAILABLE, horizontal=True, index=len(AVAILABLE) - 1 if "Ensemble" in AVAILABLE else 0)

    row = pd.DataFrame([{f: st.session_state[f] for f in FEATURES}])
    preds = predict(row)
    score = float(preds[model_name][0])
    grade = str(to_grade([score])[0])

    with right:
        st.subheader("Hasil prediksi")
        fig = go.Figure(go.Indicator(
            mode="gauge+number", value=round(score, 1), number={"suffix": " / 100", "font": {"size": 40}},
            gauge={"axis": {"range": [0, 100]}, "bar": {"color": "#1f3b73", "thickness": 0.28},
                   "steps": [{"range": [lo, hi], "color": GRADE_COLORS[g]} for g, (lo, hi) in
                             zip(GRADE_LABELS, [(0, 40), (40, 55), (55, 70), (70, 85), (85, 100)])]},
        ))
        fig.update_layout(height=260, margin=dict(l=20, r=20, t=10, b=0))
        st.plotly_chart(fig, width="stretch")
        st.markdown(
            f'<span class="grade-badge" style="background:{GRADE_COLORS[grade]}">Kategori {grade}</span> '
            f'&nbsp; <span style="opacity:.75">rentang skor {GRADE_RANGES[grade]} · model: <b>{model_name}</b></span>',
            unsafe_allow_html=True,
        )
        st.caption(f"Rata-rata galat model pada data uji ≈ ±{A['metrics']['metrics']['XGBoost (tuned)']['MAE']:.1f} poin (MAE), "
                   "jadi anggap hasil ini perkiraan, bukan nilai pasti.")

        if len(preds) > 1:
            cmp_df = pd.DataFrame({"Model": list(preds), "Skor": [float(v[0]) for v in preds.values()]})
            fb = go.Figure(go.Bar(x=cmp_df["Skor"], y=cmp_df["Model"], orientation="h",
                                  marker_color=["#2E86AB", "#F18F01", "#3B8B5A"][: len(cmp_df)],
                                  text=cmp_df["Skor"].round(1), textposition="outside"))
            fb.update_layout(height=170, margin=dict(l=0, r=30, t=25, b=0), xaxis=dict(range=[0, 105]),
                             title=dict(text="Perbandingan prediksi antar model", font=dict(size=14)))
            st.plotly_chart(fb, width="stretch")

    st.divider()
    x1, x2 = st.columns(2, gap="large")

    with x1:
        st.subheader("🧠 Mengapa skor ini? (SHAP)")
        contrib, base = shap_contributions(row)
        contrib = contrib.sort_values(key=np.abs)
        labels = [f"{FEATURE_LABEL[i]} = {st.session_state[i]}" for i in contrib.index]
        fs = go.Figure(go.Bar(
            x=contrib.values, y=labels, orientation="h",
            marker_color=["#54a24b" if v >= 0 else "#e45756" for v in contrib.values],
            text=[f"{v:+.1f}" for v in contrib.values], textposition="outside",
        ))
        fs.update_layout(height=430, margin=dict(l=0, r=30, t=10, b=0), xaxis_title="kontribusi terhadap skor (poin)")
        st.plotly_chart(fs, width="stretch")
        top_pos = contrib[contrib > 0].sort_values(ascending=False).head(2)
        top_neg = contrib[contrib < 0].sort_values().head(2)
        parts = []
        if len(top_pos):
            parts.append("menaikkan skor: " + ", ".join(f"**{FEATURE_LABEL[i].lower()}** ({v:+.1f})" for i, v in top_pos.items()))
        if len(top_neg):
            parts.append("menurunkan skor: " + ", ".join(f"**{FEATURE_LABEL[i].lower()}** ({v:+.1f})" for i, v in top_neg.items()))
        st.caption(f"Skor dasar rata-rata ≈ {base:.1f}. Faktor utama {'; '.join(parts)}. "
                   "(Penjelasan dihitung dari model XGBoost.)")

    with x2:
        st.subheader("🔮 Simulasi what-if")
        sweep_feat = st.selectbox("Ubah satu faktor, lihat dampaknya", ["study_hours", "class_attendance", "sleep_hours"],
                                  format_func=lambda f: FEATURE_LABEL[f])
        lo, hi = {"study_hours": (0.0, 8.0), "class_attendance": (40.0, 100.0), "sleep_hours": (4.0, 10.0)}[sweep_feat]
        grid = np.linspace(lo, hi, 50)
        sweep = pd.concat([row] * len(grid), ignore_index=True)
        sweep[sweep_feat] = grid
        yy = predict(sweep)[model_name]
        fw = go.Figure()
        fw.add_trace(go.Scatter(x=grid, y=yy, mode="lines", line=dict(color="#2E86AB", width=3), name="prediksi"))
        fw.add_trace(go.Scatter(x=[st.session_state[sweep_feat]], y=[score], mode="markers",
                                marker=dict(size=13, color="#e45756"), name="kondisi saat ini"))
        fw.update_layout(height=430, margin=dict(l=0, r=0, t=10, b=0), xaxis_title=FEATURE_LABEL[sweep_feat],
                         yaxis_title="prediksi skor", yaxis_range=[0, 100], legend=dict(orientation="h", y=1.08))
        st.plotly_chart(fw, width="stretch")
        st.caption("Faktor lain dipertahankan sama. Ini hubungan menurut model pada data, bukan bukti sebab-akibat.")

# ==========================================================================
# TAB 2 – BATCH
# ==========================================================================
with tab_batch:
    st.subheader("Prediksi banyak mahasiswa sekaligus")
    st.write("Unggah CSV dengan kolom berikut (kolom `id` / `exam_score` boleh ada, akan diabaikan):")
    st.code(", ".join(FEATURES), language="text")
    up = st.file_uploader("File CSV", type="csv")
    use_demo = st.button("Gunakan data contoh (300 baris acak dari data uji)")
    df_in = None
    if up is not None:
        df_in = pd.read_csv(up)
    elif use_demo or st.session_state.get("demo_batch"):
        st.session_state["demo_batch"] = True
        df_in = pd.read_csv(DATA / "sample_test_split.csv").sample(300, random_state=1).reset_index(drop=True)

    if df_in is not None:
        missing = [c for c in FEATURES if c not in df_in.columns]
        if missing:
            st.error(f"Kolom tidak ditemukan: {', '.join(missing)}")
        else:
            bad = []
            for c, allowed in CHOICES.items():
                invalid = ~df_in[c].isin(allowed)
                if invalid.any():
                    bad.append(f"`{c}`: {int(invalid.sum())} baris bernilai di luar {allowed}")
            for c in NUMERIC:
                if df_in[c].isnull().any():
                    bad.append(f"`{c}`: ada nilai kosong")
            if bad:
                st.error("Data tidak valid:\n\n- " + "\n- ".join(bad))
            else:
                p = predict(df_in)
                res = df_in.copy()
                for k, v in p.items():
                    res[f"pred_{k.lower().replace(' ', '_')}"] = v.round(2)
                final_col = f"pred_{model_name.lower().replace(' ', '_')}" if model_name in p else "pred_xgboost"
                res["kategori"] = to_grade(res[final_col])
                m1, m2, m3 = st.columns(3)
                m1.metric("Jumlah baris", f"{len(res):,}")
                m2.metric("Rata-rata prediksi", f"{res[final_col].mean():.1f}")
                m3.metric("Kategori terbanyak", res["kategori"].mode().iat[0])
                if "exam_score" in df_in.columns:
                    mae = float(np.abs(df_in["exam_score"] - res[final_col]).mean())
                    st.info(f"Kolom exam_score terdeteksi → MAE model ({model_name}) pada file ini: **{mae:.2f}** poin.")
                cnt = res["kategori"].value_counts().reindex(GRADE_LABELS).fillna(0)
                fh = go.Figure(go.Bar(x=cnt.index, y=cnt.values, marker_color=[GRADE_COLORS[g] for g in cnt.index]))
                fh.update_layout(height=260, margin=dict(l=0, r=0, t=25, b=0), title="Sebaran kategori hasil prediksi")
                st.plotly_chart(fh, width="stretch")
                st.dataframe(res.head(200), width="stretch")
                st.download_button("⬇️ Unduh hasil (CSV)", res.to_csv(index=False).encode(), "hasil_prediksi.csv", "text/csv")

# ==========================================================================
# TAB 3 – PERBANDINGAN MODEL
# ==========================================================================
with tab_cmp:
    M = A["metrics"]
    st.subheader("Perbandingan model pada data uji")
    st.caption(f"{M['test_size']:,} baris data uji (20% dari train.csv, tidak dipakai saat training/tuning). "
               "Kategori nilai: E ≤40, D 40–55, C 55–70, B 70–85, A >85 → dipakai untuk Accuracy & F1.")
    tbl = pd.DataFrame(M["metrics"]).T[["RMSE", "MAE", "R2", "Accuracy", "F1_macro", "F1_weighted"]]
    st.dataframe(
        tbl.style.format("{:.4f}").highlight_min(subset=["RMSE", "MAE"], color="#cfe8d5")
        .highlight_max(subset=["R2", "Accuracy", "F1_macro", "F1_weighted"], color="#cfe8d5"),
        width="stretch",
    )
    names = list(tbl.index)
    short = ["Baseline", "XGBoost", "FNN", "Ensemble"]
    colors = ["#9A9A9A", "#2E86AB", "#F18F01", "#3B8B5A"]
    g1, g2 = st.columns(2)
    for col, metric, title in [(g1, "RMSE", "RMSE (lebih kecil lebih baik)"), (g2, "F1_macro", "F1-macro (lebih besar lebih baik)")]:
        fm = go.Figure(go.Bar(x=short, y=tbl[metric], marker_color=colors, text=tbl[metric].round(4), textposition="outside"))
        fm.update_layout(height=320, title=title, margin=dict(l=0, r=0, t=40, b=0),
                         yaxis_range=[tbl[metric].min() * 0.97, tbl[metric].max() * 1.02])
        col.plotly_chart(fm, width="stretch")
    st.caption("Sumbu-y sengaja dipotong agar selisih kecil terlihat — perhatikan angka di atas batang.")

    best = tbl["RMSE"].drop(index=names[0]).idxmin()
    gap = tbl.loc[names[0], "RMSE"] - tbl.loc[best, "RMSE"]
    st.markdown(
        f"""**Analisis singkat**
- Model terbaik berdasarkan RMSE: **{best}** (RMSE {tbl.loc[best, 'RMSE']:.3f}). Selisihnya terhadap regresi linear (baseline) hanya **{gap:.3f}** poin,
  artinya hubungan fitur → skor pada dataset ini sebagian besar mendekati linear dan sisanya noise acak yang tidak bisa dijelaskan model apa pun.
- Feedforward NN tidak mengalahkan XGBoost; untuk data tabular, model berbasis pohon umumnya lebih efisien dan sudah menangkap interaksi antar-fitur.
- Ensemble memilih bobot XGBoost **{M['ensemble_weight_xgb']:.2f}** pada data validasi; karena FNN kurang kuat, manfaat ensemble sangat kecil.
- Accuracy 5 kategori hanya ≈{tbl['Accuracy'].max():.0%} karena galat ±{tbl['MAE'].min():.1f} poin sering melewati batas kategori; sebagian besar kesalahan jatuh ke kategori bersebelahan (lihat confusion matrix)."""
    )
    st.image(str(ASSETS / "confusion_matrices.png"), caption="Confusion matrix (dinormalisasi per kelas aktual)", width="stretch")
    st.image(str(ASSETS / "actual_vs_predicted.png"), caption="Aktual vs prediksi & distribusi residual", width="stretch")
    h1, h2 = st.columns(2)
    h1.image(str(ASSETS / "fnn_training_history.png"), caption="Riwayat training FNN", width="stretch")
    with h2:
        xi, fi = A["xgb_info"], A["fnn_info"]
        st.markdown(
            f"""**Konfigurasi model**
- **XGBoost** — {xi['best_iteration']} pohon, learning rate {xi['params']['learning_rate']}, max_depth {xi['params']['max_depth']},
  subsample {xi['params']['subsample']}, colsample_bytree {xi['params']['colsample_bytree']}, min_child_weight {xi['params']['min_child_weight']},
  reg_lambda {xi['params']['reg_lambda']} (hasil random search).
- **Feedforward NN** — Dense 256→128→64→1 (BatchNorm, ReLU, Dropout 0.2), {fi['params']:,} parameter, Adam + ReduceLROnPlateau,
  early stopping, {fi['epochs_run']} epoch, batch {fi['batch_size']}."""
        )

# ==========================================================================
# TAB 4 – EDA & XAI
# ==========================================================================
with tab_eda:
    st.subheader("Eksplorasi data")
    info = A["info"]
    d1, d2, d3, d4 = st.columns(4)
    d1.metric("Jumlah baris", f"{info['n_rows']:,}")
    d2.metric("Jumlah kolom", info["n_columns"])
    d3.metric("Nilai kosong", info["missing_values"])
    d4.metric("Baris duplikat", info["duplicate_rows"])
    e1, e2 = st.columns(2)
    e1.image(str(ASSETS / "eda_target_dist.png"), width="stretch")
    e2.image(str(ASSETS / "eda_correlation.png"), width="stretch")
    e3, e4 = st.columns(2)
    e3.image(str(ASSETS / "eda_study_hours.png"), width="stretch")
    e4.image(str(ASSETS / "eda_categorical.png"), width="stretch")

    st.subheader("Explainable AI (SHAP) — gambaran global")
    s1, s2 = st.columns(2)
    s1.image(str(ASSETS / "shap_summary.png"), caption="Setiap titik = satu mahasiswa; warna = nilai fitur", width="stretch")
    s2.image(str(ASSETS / "shap_importance.png"), width="stretch")
    st.caption("Jam belajar dan kehadiran kelas adalah faktor paling berpengaruh menurut model; metode belajar, kualitas tidur, "
               "dan fasilitas berada di tingkat menengah. Usia, gender, program studi, tingkat kesulitan ujian, dan akses internet hampir tidak berpengaruh.")
    with st.expander("Contoh data (5.000 baris acak dari data uji)"):
        st.dataframe(pd.read_csv(DATA / "sample_test_split.csv").head(100), width="stretch")

# ==========================================================================
# TAB 5 – TENTANG
# ==========================================================================
with tab_about:
    st.subheader("Tentang proyek")
    st.markdown(
        """
**Tujuan** — memprediksi `exam_score` (0–100) mahasiswa dari kebiasaan belajar, kondisi tidur, dan lingkungan belajar,
serta menjelaskan faktor yang paling memengaruhi hasilnya.

**Dataset** — *Predicting Student Test Scores*, Kaggle Playground Series Season 6 Episode 1
([kaggle.com/competitions/playground-series-s6e1](https://www.kaggle.com/competitions/playground-series-s6e1)).
Data sintetis berisi 630.000 baris × 13 kolom (11 fitur + `id` + target). Hanya `train.csv` yang punya label sehingga
evaluasi dilakukan dengan membagi `train.csv` menjadi latih/validasi/uji.

**Pipeline** — preprocessing (StandardScaler, Ordinal, One-Hot; di-fit hanya pada data latih) → tuning XGBoost (random search)
→ latih Feedforward NN (Keras) → ensemble berbobot (bobot dipilih di data validasi) → evaluasi di data uji → SHAP.

**Catatan penting** — data bersifat sintetis dan berisi noise, sehingga prediksi di sini cocok untuk demonstrasi teknik ML,
bukan untuk menilai mahasiswa sungguhan.
"""
    )
    st.dataframe(
        pd.DataFrame({"Fitur": [FEATURE_LABEL[f] for f in FEATURES], "Kolom": FEATURES,
                      "Tipe": ["numerik"] * 4 + ["ordinal"] * 4 + ["kategorikal"] * 3}),
        hide_index=True, width="stretch",
    )
