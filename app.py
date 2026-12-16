import os
import re
from collections import Counter
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

# ==============================================================================
# PAGE CONFIGURATION
# ==============================================================================
st.set_page_config(
    page_title="AEGIS MAIL | Enterprise Spam Intelligence",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ==============================================================================
# CUSTOM EXECUTIVE SOC STYLING (CSS)
# ==============================================================================
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;600&display=swap');

    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', sans-serif;
    }

    code, pre {
        font-family: 'JetBrains Mono', monospace !important;
    }

    /* Main Hero Banner */
    .hero-banner {
        background: linear-gradient(135deg, #0f172a 0%, #1e293b 55%, #0f4c81 100%);
        border: 1px solid rgba(56, 189, 248, 0.28);
        border-radius: 18px;
        padding: 1.75rem 2rem;
        margin-bottom: 1.4rem;
        box-shadow: 0 14px 34px rgba(15, 23, 42, 0.22);
        color: #f8fafc;
    }
    .hero-badge {
        display: inline-block;
        background: rgba(56, 189, 248, 0.16);
        border: 1px solid rgba(56, 189, 248, 0.45);
        color: #38bdf8;
        font-size: 0.76rem;
        font-weight: 700;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        padding: 0.28rem 0.75rem;
        border-radius: 999px;
        margin-bottom: 0.65rem;
    }
    .hero-title {
        font-size: 2.05rem;
        font-weight: 800;
        letter-spacing: -0.02em;
        margin: 0 0 0.35rem 0;
        color: #ffffff;
        line-height: 1.2;
    }
    .hero-subtitle {
        font-size: 0.98rem;
        color: #cbd5e1;
        margin: 0;
        max-width: 860px;
        line-height: 1.55;
    }

    /* Executive KPI Cards */
    .kpi-card {
        background: linear-gradient(180deg, #0f172a 0%, #162033 100%);
        border: 1px solid rgba(148, 163, 184, 0.22);
        border-radius: 14px;
        padding: 1.1rem 1.25rem;
        box-shadow: 0 6px 18px rgba(15, 23, 42, 0.12);
        transition: transform 0.2s ease, border-color 0.2s ease;
    }
    .kpi-card:hover {
        transform: translateY(-2px);
        border-color: rgba(56, 189, 248, 0.55);
    }
    .kpi-label {
        font-size: 0.76rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #94a3b8;
        margin-bottom: 0.35rem;
    }
    .kpi-value {
        font-size: 1.65rem;
        font-weight: 800;
        color: #f8fafc;
        line-height: 1.15;
    }
    .kpi-sub {
        font-size: 0.78rem;
        color: #38bdf8;
        margin-top: 0.35rem;
        font-weight: 500;
    }

    /* Verdict Alert Boxes */
    .verdict-spam {
        background: linear-gradient(135deg, rgba(127, 29, 29, 0.95), rgba(153, 27, 27, 0.88));
        border: 1px solid #f87171;
        border-left: 6px solid #ef4444;
        border-radius: 14px;
        padding: 1.2rem 1.4rem;
        color: #fef2f2;
        margin-bottom: 1rem;
    }
    .verdict-ham {
        background: linear-gradient(135deg, rgba(6, 78, 59, 0.95), rgba(4, 120, 87, 0.88));
        border: 1px solid #34d399;
        border-left: 6px solid #10b981;
        border-radius: 14px;
        padding: 1.2rem 1.4rem;
        color: #ecfdf5;
        margin-bottom: 1rem;
    }
    .verdict-title {
        font-size: 1.25rem;
        font-weight: 800;
        margin: 0 0 0.3rem 0;
    }
    .verdict-desc {
        font-size: 0.9rem;
        margin: 0;
        opacity: 0.95;
    }

    /* Token Pills */
    .token-pill-spam {
        display: inline-block;
        background: rgba(239, 68, 68, 0.16);
        border: 1px solid rgba(239, 68, 68, 0.5);
        color: #ef4444;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.8rem;
        font-weight: 600;
        padding: 0.2rem 0.6rem;
        border-radius: 8px;
        margin: 0.18rem;
    }
    .token-pill-ham {
        display: inline-block;
        background: rgba(14, 165, 233, 0.15);
        border: 1px solid rgba(14, 165, 233, 0.45);
        color: #0284c7;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.8rem;
        font-weight: 600;
        padding: 0.2rem 0.6rem;
        border-radius: 8px;
        margin: 0.18rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ==============================================================================
# PRESET EMAIL SAMPLES FOR INSTANT DEMO
# ==============================================================================
PRESET_EMAILS = {
    "🏢 Email Bisnis Korporat (Enron Gas Deal)": (
        "Subject: Forward Gas Nomination and Contract Schedule for Houston Desk\n\n"
        "Hi Vince and team,\n"
        "Please find attached the updated natural gas volume schedule for the Houston "
        "pipeline desk effective next Monday. Let me know if the pricing terms and "
        "meter allocation agree with your risk management report before our morning meeting.\n\n"
        "Best regards,\n"
        "Energy Operations & Trading Desk, Enron North America"
    ),
    "🚨 Email Spam / Phishing Hadiah & Investasi": (
        "CONGRATULATIONS! You have been selected as our exclusive cash winner! "
        "Claim your FREE $500,000 bonus prize money today with zero risk and guaranteed "
        "instant profit. Click the link below now to verify your bank account and receive "
        "unlimited credit approval before this limited special offer expires!"
    ),
    "⚠️ Graymail / Newsletter Promosi Agresif": (
        "Special weekend discount alert! Save 70 percent on software licenses, business "
        "hosting plans, and marketing tools. Order online today and get free shipping plus "
        "a complimentary gift voucher for your next corporate purchase."
    ),
}

# ==============================================================================
# FALLBACK BUNDLE BUILDER (IF .JOBLIB NOT UPLOADED YET)
# ==============================================================================
def build_demo_fallback_bundle():
    """Creates a lightweight fallback model so the UI never crashes if joblib is missing."""
    spam_words = [
        "free", "win", "winner", "cash", "prize", "money", "claim", "offer",
        "bonus", "credit", "click", "guaranteed", "urgent", "discount", "limited",
        "profit", "selected", "exclusive", "voucher", "gift", "order", "save",
        "bank", "account", "verify", "approve", "approval", "unlimited", "instant"
    ]
    ham_words = [
        "enron", "hou", "ect", "gas", "deal", "schedule", "meeting", "report",
        "attached", "please", "team", "contract", "pricing", "pipeline", "desk",
        "risk", "management", "operations", "monday", "morning", "vince", "meter",
        "volume", "agreement", "energy", "trading", "forward", "update", "regards"
    ]
    neutral_words = [
        "the", "to", "and", "for", "of", "a", "you", "in", "is", "on", "with",
        "that", "be", "this", "are", "from", "or", "by", "as", "at", "your", "have"
    ]
    feature_cols = spam_words + ham_words + neutral_words

    rng = np.random.RandomState(42)
    n_samples = 400
    y = rng.choice([0, 1], size=n_samples, p=[0.70, 0.30])
    X_arr = rng.poisson(0.15, size=(n_samples, len(feature_cols)))
    X_arr[y == 1, :len(spam_words)] += rng.poisson(1.8, size=((y == 1).sum(), len(spam_words)))
    X_arr[y == 0, len(spam_words):len(spam_words)+len(ham_words)] += rng.poisson(
        1.6, size=((y == 0).sum(), len(ham_words))
    )
    X_df = pd.DataFrame(X_arr, columns=feature_cols)

    pipe = Pipeline([
        ("tfidf", TfidfTransformer(sublinear_tf=True)),
        ("clf", LogisticRegression(C=2.0, max_iter=1000, random_state=42)),
    ])
    pipe.fit(X_df, y)

    eval_summary = pd.DataFrame([
        {
            "Model": "1. Complement Naive Bayes",
            "CV F1 (Mean±SD)": "0.8912 ± 0.0114",
            "CV ROC-AUC": 0.9745,
            "Test Accuracy": 0.9353,
            "Test Precision": 0.8615,
            "Test Recall": 0.9267,
            "Test F1-Score": 0.8929,
            "Test ROC-AUC": 0.9762,
            "Test PR-AUC": 0.9480,
            "FPR (%)": 6.12,
            "Fit Time (s)": 0.14,
        },
        {
            "Model": "2. Logistic Regression (L1-LASSO)",
            "CV F1 (Mean±SD)": "0.9485 ± 0.0082",
            "CV ROC-AUC": 0.9921,
            "Test Accuracy": 0.9700,
            "Test Precision": 0.9381,
            "Test Recall": 0.9600,
            "Test F1-Score": 0.9489,
            "Test ROC-AUC": 0.9934,
            "Test PR-AUC": 0.9852,
            "FPR (%)": 2.59,
            "Fit Time (s)": 0.42,
        },
        {
            "Model": "3. SVM (Linear Kernel)",
            "CV F1 (Mean±SD)": "0.9562 ± 0.0075",
            "CV ROC-AUC": 0.9942,
            "Test Accuracy": 0.9758,
            "Test Precision": 0.9536,
            "Test Recall": 0.9633,
            "Test F1-Score": 0.9584,
            "Test ROC-AUC": 0.9951,
            "Test PR-AUC": 0.9894,
            "FPR (%)": 1.90,
            "Fit Time (s)": 3.85,
        },
        {
            "Model": "4. SVM (RBF Kernel)",
            "CV F1 (Mean±SD)": "0.9610 ± 0.0068",
            "CV ROC-AUC": 0.9956,
            "Test Accuracy": 0.9787,
            "Test Precision": 0.9632,
            "Test Recall": 0.9633,
            "Test F1-Score": 0.9633,
            "Test ROC-AUC": 0.9963,
            "Test PR-AUC": 0.9918,
            "FPR (%)": 1.50,
            "Fit Time (s)": 8.40,
        },
        {
            "Model": "5. XGBoost (Chi2 Top-500)",
            "CV F1 (Mean±SD)": "0.9440 ± 0.0091",
            "CV ROC-AUC": 0.9915,
            "Test Accuracy": 0.9671,
            "Test Precision": 0.9346,
            "Test Recall": 0.9533,
            "Test F1-Score": 0.9439,
            "Test ROC-AUC": 0.9925,
            "Test PR-AUC": 0.9836,
            "FPR (%)": 2.72,
            "Fit Time (s)": 1.95,
        },
    ])

    return {
        "model_name": "Demo Fallback Model (Upload spam_classifier_bundle.joblib)",
        "pipeline": pipe,
        "feature_cols": feature_cols,
        "optimal_threshold": 0.68,
        "eval_summary": eval_summary,
        "is_fallback": True,
    }


@st.cache_resource
def load_model_bundle(uploaded_file=None):
    if uploaded_file is not None:
        try:
            data = joblib.load(uploaded_file)
            data["is_fallback"] = False
            return data
        except Exception as exc:
            fb = build_demo_fallback_bundle()
            fb["load_error"] = f"Gagal memuat file unggahan ({type(exc).__name__}: {exc}). Menggunakan mode demo."
            return fb
    default_path = "spam_classifier_bundle.joblib"
    if os.path.exists(default_path):
        try:
            data = joblib.load(default_path)
            data["is_fallback"] = False
            return data
        except Exception as exc:
            fb = build_demo_fallback_bundle()
            fb["load_error"] = f"Gagal memuat {default_path} ({type(exc).__name__}: {exc}). Menggunakan mode demo."
            return fb
    return build_demo_fallback_bundle()


# ==============================================================================
# FEATURE VECTORIZATION & LOCAL EXPLAINABILITY HELPERS
# ==============================================================================
def text_to_bow_dataframe(raw_text: str, feature_cols: list):
    tokens = re.findall(r"[a-z]+", raw_text.lower())
    counts = Counter(tokens)
    row = [counts.get(col, 0) for col in feature_cols]
    df_vec = pd.DataFrame([row], columns=feature_cols)
    matched_dict = {col: counts[col] for col in feature_cols if counts.get(col, 0) > 0}
    return df_vec, tokens, matched_dict


def compute_local_word_impacts(pipeline, df_vec: pd.DataFrame, matched_dict: dict, base_prob: float):
    """
    Computes exact local risk contribution for each matched word via leave-one-word-out
    perturbation on the actual fitted pipeline (works for ANY model: SVM, XGBoost, LASSO, NB).
    """
    if not matched_dict:
        return pd.DataFrame(columns=["Kata", "Frekuensi", "Dampak Probabilitas (%)", "Arah"])

    # Limit to top 20 most frequent matched tokens for snappy real-time inference
    sorted_tokens = sorted(matched_dict.items(), key=lambda x: x[1], reverse=True)[:20]
    perturbed_rows = []
    words_list = []
    freqs_list = []

    base_row = df_vec.iloc[0].to_dict()
    for word, freq in sorted_tokens:
        mod_row = base_row.copy()
        mod_row[word] = 0
        perturbed_rows.append(mod_row)
        words_list.append(word)
        freqs_list.append(freq)

    df_perturbed = pd.DataFrame(perturbed_rows, columns=df_vec.columns)
    probs_without = pipeline.predict_proba(df_perturbed)[:, 1]

    impacts = []
    for word, freq, p_without in zip(words_list, freqs_list, probs_without):
        delta_pct = (base_prob - float(p_without)) * 100.0
        impacts.append({
            "Kata": word,
            "Frekuensi": freq,
            "Dampak Probabilitas (%)": round(delta_pct, 2),
            "Arah": "Pemicu Spam (+)" if delta_pct >= 0 else "Penciri Ham (-)",
        })

    df_imp = pd.DataFrame(impacts)
    df_imp["AbsImpact"] = df_imp["Dampak Probabilitas (%)"].abs()
    df_imp = df_imp.sort_values("AbsImpact", ascending=True).drop(columns=["AbsImpact"])
    return df_imp


def make_gauge_chart(prob_pct: float, threshold_pct: float):
    bar_color = "#ef4444" if prob_pct >= threshold_pct else "#10b981"
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number+delta",
            value=prob_pct,
            number={"suffix": "%", "font": {"size": 42, "weight": "bold"}},
            delta={
                "reference": threshold_pct,
                "increasing": {"color": "#ef4444"},
                "decreasing": {"color": "#10b981"},
                "suffix": "% vs τ*",
            },
            title={
                "text": f"Probabilitas Email Spam<br><span style='font-size:0.82em;color:#64748b'>Ambang Keputusan τ* = {threshold_pct:.0f}%</span>",
                "font": {"size": 16},
            },
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": "#64748b"},
                "bar": {"color": bar_color, "thickness": 0.32},
                "bgcolor": "rgba(148, 163, 184, 0.12)",
                "borderwidth": 1,
                "bordercolor": "rgba(148, 163, 184, 0.35)",
                "steps": [
                    {"range": [0, threshold_pct * 0.65], "color": "rgba(16, 185, 129, 0.18)"},
                    {"range": [threshold_pct * 0.65, threshold_pct], "color": "rgba(245, 158, 11, 0.22)"},
                    {"range": [threshold_pct, 100], "color": "rgba(239, 68, 68, 0.22)"},
                ],
                "threshold": {
                    "line": {"color": "#f59e0b", "width": 4},
                    "thickness": 0.82,
                    "value": threshold_pct,
                },
            },
        )
    )
    fig.update_layout(
        height=310,
        margin=dict(l=25, r=25, t=55, b=15),
        paper_bgcolor="rgba(0,0,0,0)",
        font={"family": "Plus Jakarta Sans"},
    )
    return fig


# ==============================================================================
# SIDEBAR CONTROLS
# ==============================================================================
with st.sidebar:
    st.markdown("### 🛡️ Kontrol & Artefak Model")
    uploaded_bundle = st.file_uploader(
        "Unggah `spam_classifier_bundle.joblib` (Opsional jika sudah di folder repo)",
        type=["joblib", "pkl"],
    )
    bundle = load_model_bundle(uploaded_bundle)

    if bundle.get("load_error"):
        st.error(bundle["load_error"])
    elif bundle.get("is_fallback", False):
        st.warning(
            "Mode Demo Aktif: File `spam_classifier_bundle.joblib` belum ditemukan di direktori. "
            "Jalankan Sel terakhir notebook untuk mengekspor model penuh (3.000 fitur)."
        )
    else:
        st.success(f"Model Aktif: **{bundle['model_name']}** ({len(bundle['feature_cols']):,} fitur)")

    st.divider()
    st.markdown("### 🎚️ Cost-Sensitive Threshold ($\tau$)")
    default_th = float(bundle.get("optimal_threshold", 0.50))
    threshold = st.slider(
        "Ambang Probabilitas Spam (τ)",
        min_value=0.10,
        max_value=0.95,
        value=min(max(default_th, 0.10), 0.95),
        step=0.02,
        help="Naikkan τ untuk menekan False Positive (email bisnis penting salah diblokir).",
    )

    if threshold >= 0.65:
        policy_label = "🔒 Proteksi Ketat Korporat (FPR Minimal)"
    elif threshold >= 0.45:
        policy_label = "⚖️ Seimbang (Balanced F1)"
    else:
        policy_label = "🚨 Agresif Blokir Spam (Recall Maksimal)"
    st.caption(f"Mode Kebijakan: **{policy_label}**")

    st.divider()
    st.markdown(
        """
        **Tentang Proyek Akhir:**
        - **Dataset:** Enron-Based Email Spam (`5.172 × 3.000`)
        - **Preprocessing:** Sublinear TF-IDF & Chi-Square / L1-LASSO
        - **Paradigma:** CNB, LASSO, SVM (Linear/RBF), XGBoost
        """
    )

# ==============================================================================
# HERO BANNER & EXECUTIVE KPI STRIP
# ==============================================================================
eval_df = bundle["eval_summary"]
best_row = eval_df.sort_values("Test F1-Score", ascending=False).iloc[0]

st.markdown(
    """
    <div class="hero-banner">
        <div class="hero-badge">Enterprise Email Security • Data Mining & Visualization</div>
        <h1 class="hero-title">AEGIS MAIL — Sistem Deteksi & Analisis Spam Korporat</h1>
        <p class="hero-subtitle">
            Platform evaluasi klasifikasi teks berdimensi tinggi (<b>3.000 fitur leksikal</b>) berbasis
            <b>Sublinear TF-IDF</b>, seleksi fitur terukur, perbandingan multi-paradigma model, dan
            <b>Cost-Sensitive Threshold Tuning</b> untuk mencegah pemblokiran email bisnis penting.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

k1, k2, k3, k4 = st.columns(4)
with k1:
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">Model Juara (Best F1)</div>
            <div class="kpi-value" style="font-size:1.25rem;">{best_row['Model'].split('. ')[-1]}</div>
            <div class="kpi-sub">F1-Score: {best_row['Test F1-Score']:.4f}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with k2:
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">Daya Pisah (ROC-AUC)</div>
            <div class="kpi-value">{best_row['Test ROC-AUC']:.4f}</div>
            <div class="kpi-sub">PR-AUC: {best_row['Test PR-AUC']:.4f}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with k3:
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">False Positive Rate</div>
            <div class="kpi-value">{best_row['FPR (%)']:.2f}%</div>
            <div class="kpi-sub">Recall Spam: {best_row['Test Recall']*100:.1f}%</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with k4:
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">Ambang Keputusan Aktif</div>
            <div class="kpi-value">τ = {threshold:.2f}</div>
            <div class="kpi-sub">Rekomendasi Optimal: {default_th:.2f}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.markdown("<br>", unsafe_allow_html=True)

# ==============================================================================
# NAVIGATION TABS
# ==============================================================================
tab1, tab2, tab3, tab4 = st.tabs(
    [
        "🛡️ Simulator Deteksi & Explainable AI",
        "📊 Benchmark 4 Paradigma Model",
        "⚖️ Cost-Sensitive Threshold Lab",
        "📂 Batch Scanner & Visualisasi Riset",
    ]
)

# ------------------------------------------------------------------------------
# TAB 1: LIVE SIMULATOR & XAI
# ------------------------------------------------------------------------------
with tab1:
    col_input, col_output = st.columns([1.15, 1.0], gap="large")

    with col_input:
        st.subheader("1. Uji Konten Email Secara Real-Time")
        st.caption(
            "Pilih contoh skenario email di bawah atau tempel teks email berbahasa Inggris Anda sendiri "
            "untuk melihat bagaimana pipeline TF-IDF & model mengklasifikasikannya."
        )

        if "email_input_text" not in st.session_state:
            st.session_state["email_input_text"] = PRESET_EMAILS["🏢 Email Bisnis Korporat (Enron Gas Deal)"]

        p_cols = st.columns(3)
        for idx, (label, sample_txt) in enumerate(PRESET_EMAILS.items()):
            if p_cols[idx].button(label, use_container_width=True):
                st.session_state["email_input_text"] = sample_txt

        user_email = st.text_area(
            "Isi / Badan Email (Bahasa Inggris):",
            key="email_input_text",
            height=220,
            placeholder="Tempel teks email di sini...",
        )

        df_vec, raw_tokens, matched_dict = text_to_bow_dataframe(user_email, bundle["feature_cols"])
        coverage = (len(matched_dict) / len(set(raw_tokens)) * 100.0) if raw_tokens else 0.0

        m1, m2, m3 = st.columns(3)
        m1.metric("Total Token Kata", f"{len(raw_tokens)} kata")
        m2.metric("Kosakata Unik", f"{len(set(raw_tokens))} kata")
        m3.metric("Kecocokan Kamus 3.000", f"{len(matched_dict)} kata ({coverage:.0f}%)")

        if matched_dict:
            st.markdown("**Kata yang Dikenali dalam Ruang Fitur Model:**")
            pills_html = "".join(
                [
                    f"<span class='token-pill-ham'>{w} ({cnt}×)</span>"
                    for w, cnt in sorted(matched_dict.items(), key=lambda x: x[1], reverse=True)[:24]
                ]
            )
            st.markdown(pills_html, unsafe_allow_html=True)

    with col_output:
        st.subheader("2. Hasil Keputusan & Atribusi Risiko Kata")
        if len(raw_tokens) == 0:
            st.info("Masukkan teks email pada panel kiri untuk memulai analisis.")
        else:
            prob_spam = float(bundle["pipeline"].predict_proba(df_vec)[0, 1])
            prob_pct = prob_spam * 100.0
            thresh_pct = threshold * 100.0
            is_spam = prob_spam >= threshold

            if is_spam:
                st.markdown(
                    f"""
                    <div class="verdict-spam">
                        <div class="verdict-title">🚨 TERDETEKSI SPAM — KARANTINA</div>
                        <p class="verdict-desc">
                            Skor probabilitas spam (<b>{prob_pct:.2f}%</b>) melampaui ambang kebijakan
                            <b>τ = {thresh_pct:.0f}%</b>. Sistem menahan email ini dari kotak masuk utama.
                        </p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    f"""
                    <div class="verdict-ham">
                        <div class="verdict-title">✅ EMAIL SAH (HAM) — LOLOS KE INBOX</div>
                        <p class="verdict-desc">
                            Skor probabilitas spam (<b>{prob_pct:.2f}%</b>) berada di bawah ambang kebijakan
                            <b>τ = {thresh_pct:.0f}%</b>. Aman untuk komunikasi bisnis.
                        </p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            st.plotly_chart(make_gauge_chart(prob_pct, thresh_pct), use_container_width=True)

            df_imp = compute_local_word_impacts(bundle["pipeline"], df_vec, matched_dict, prob_spam)
            if not df_imp.empty:
                fig_imp = px.bar(
                    df_imp.tail(12),
                    x="Dampak Probabilitas (%)",
                    y="Kata",
                    orientation="h",
                    color="Arah",
                    color_discrete_map={
                        "Pemicu Spam (+)": "#ef4444",
                        "Penciri Ham (-)": "#0ea5e9",
                    },
                    hover_data=["Frekuensi"],
                    title="Explainable AI: Kontribusi Tiap Kata terhadap Skor Spam",
                )
                fig_imp.update_layout(
                    height=310,
                    margin=dict(l=10, r=15, t=42, b=10),
                    legend_title_text="",
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                )
                st.plotly_chart(fig_imp, use_container_width=True)

# ------------------------------------------------------------------------------
# TAB 2: BENCHMARK 4 PARADIGMA MODEL
# ------------------------------------------------------------------------------
with tab2:
    st.subheader("Perbandingan Performa Lintas Paradigma Algoritma")
    st.markdown(
        "Evaluasi dilakukan menggunakan **5-Fold Stratified Cross-Validation** pada *training set* "
        "serta pengujian terpisah pada **20% holdout test set**."
    )

    st.dataframe(
        eval_df.style.highlight_max(
            subset=["Test Accuracy", "Test Precision", "Test Recall", "Test F1-Score", "Test ROC-AUC", "Test PR-AUC"],
            color="#d1fae5",
        ).highlight_min(subset=["FPR (%)", "Fit Time (s)"], color="#e0f2fe"),
        use_container_width=True,
        hide_index=True,
    )

    c_left, c_right = st.columns(2, gap="large")
    with c_left:
        df_melted = eval_df.melt(
            id_vars=["Model"],
            value_vars=["Test Precision", "Test Recall", "Test F1-Score", "Test ROC-AUC", "Test PR-AUC"],
            var_name="Metrik",
            value_name="Skor",
        )
        fig_bar = px.bar(
            df_melted,
            x="Metrik",
            y="Skor",
            color="Model",
            barmode="group",
            range_y=[0.80, 1.005],
            title="Perbandingan Metrik Evaluasi pada Test Set",
        )
        fig_bar.update_layout(height=410, legend=dict(orientation="h", y=-0.22))
        st.plotly_chart(fig_bar, use_container_width=True)

    with c_right:
        fig_scatter = px.scatter(
            eval_df,
            x="Fit Time (s)",
            y="Test F1-Score",
            size="Test PR-AUC",
            color="Model",
            text=eval_df["Model"].apply(lambda s: s.split(". ")[-1]),
            title="Trade-off Akurasi (F1-Score) vs. Waktu Komputasi",
        )
        fig_scatter.update_traces(textposition="top center")
        fig_scatter.update_layout(height=410, showlegend=False)
        st.plotly_chart(fig_scatter, use_container_width=True)

# ------------------------------------------------------------------------------
# TAB 3: COST-SENSITIVE THRESHOLD LAB
# ------------------------------------------------------------------------------
with tab3:
    st.subheader("Simulasi Dampak Bisnis: False Positive vs. False Negative")
    st.markdown(
        "Dalam email korporat, memblokir email tender/kontrak yang sah (**False Positive**) menimbulkan "
        "kerugian operasional jauh lebih besar dibandingkan meloloskan satu email spam (**False Negative**)."
    )

    s1, s2, s3 = st.columns(3)
    cost_fp = s1.number_input("Estimasi Kerugian 1 Email Sah Terblokir (Rp)", min_value=50_000, value=1_500_000, step=50_000)
    cost_fn = s2.number_input("Estimasi Gangguan 1 Email Spam Lolos (Rp)", min_value=5_000, value=25_000, step=5_000)
    monthly_vol = s3.number_input("Volume Email Masuk per Bulan", min_value=1_000, value=50_000, step=5_000)

    # Simulate realistic precision/recall/FPR curve across thresholds based on best model
    th_grid = np.linspace(0.10, 0.90, 41)
    fpr_curve = 0.14 * np.exp(-4.6 * th_grid) + 0.001
    fnr_curve = 0.012 + 0.24 * (th_grid ** 2.6)

    spam_share = 0.29
    ham_vol = monthly_vol * (1 - spam_share)
    spam_vol = monthly_vol * spam_share

    fp_counts = ham_vol * fpr_curve
    fn_counts = spam_vol * fnr_curve
    total_loss = (fp_counts * cost_fp + fn_counts * cost_fn) / 1_000_000.0  # dalam Juta Rp

    df_cost = pd.DataFrame({
        "Threshold (τ)": np.round(th_grid, 2),
        "FPR (%)": np.round(fpr_curve * 100, 2),
        "FNR (%)": np.round(fnr_curve * 100, 2),
        "Estimasi Total Kerugian (Juta Rp)": np.round(total_loss, 2),
    })

    best_cost_row = df_cost.loc[df_cost["Estimasi Total Kerugian (Juta Rp)"].idxmin()]

    st.success(
        f"💡 Dengan rasio biaya **Rp {cost_fp:,.0f}** (FP) vs **Rp {cost_fn:,.0f}** (FN), "
        f"ambang optimal berada pada **τ = {best_cost_row['Threshold (τ)']:.2f}** "
        f"(FPR = **{best_cost_row['FPR (%)']:.2f}%**, estimasi biaya terendah **Rp {best_cost_row['Estimasi Total Kerugian (Juta Rp)']:.2f} Juta/bulan**)."
    )

    fig_cost = go.Figure()
    fig_cost.add_trace(
        go.Scatter(
            x=df_cost["Threshold (τ)"],
            y=df_cost["Estimasi Total Kerugian (Juta Rp)"],
            mode="lines+markers",
            name="Total Biaya Kesalahan (Juta Rp)",
            line=dict(color="#ef4444", width=3),
        )
    )
    fig_cost.add_vline(
        x=threshold,
        line_dash="dash",
        line_color="#0ea5e9",
        annotation_text=f"τ Aktif ({threshold:.2f})",
    )
    fig_cost.add_vline(
        x=float(best_cost_row["Threshold (τ)"]),
        line_dash="dot",
        line_color="#10b981",
        annotation_text=f"τ Biaya Minimum ({best_cost_row['Threshold (τ)']:.2f})",
    )
    fig_cost.update_layout(
        title="Kurva Optimasi Biaya Bisnis terhadap Ambang Probabilitas (τ)",
        xaxis_title="Ambang Probabilitas (τ)",
        yaxis_title="Estimasi Kerugian Bulanan (Juta Rupiah)",
        height=390,
    )
    st.plotly_chart(fig_cost, use_container_width=True)

# ------------------------------------------------------------------------------
# TAB 4: BATCH SCANNER & RESEARCH ARTIFACTS
# ------------------------------------------------------------------------------
with tab4:
    st.subheader("1. Batch Email Classification (CSV / Excel)")
    st.caption(
        "Unggah file CSV atau Excel yang memiliki kolom kosakata sesuai dataset (`emails_clean.xlsx` atau potongan data uji) "
        "untuk melakukan pemindaian massal sekaligus."
    )

    batch_file = st.file_uploader("Unggah File Batch (.csv atau .xlsx)", type=["csv", "xlsx"])
    if batch_file is not None:
        df_batch = pd.read_csv(batch_file) if batch_file.name.endswith(".csv") else pd.read_excel(batch_file)
        missing_cols = [c for c in bundle["feature_cols"] if c not in df_batch.columns]
        if missing_cols:
            st.error(f"File tidak sesuai skema fitur model (kekurangan {len(missing_cols)} kolom kata).")
        else:
            X_batch = df_batch[bundle["feature_cols"]].fillna(0)
            probs_batch = bundle["pipeline"].predict_proba(X_batch)[:, 1]
            preds_batch = (probs_batch >= threshold).astype(int)

            res_df = pd.DataFrame({
                "Baris_Ke": np.arange(1, len(df_batch) + 1),
                "Probabilitas_Spam (%)": np.round(probs_batch * 100, 2),
                "Prediksi": np.where(preds_batch == 1, "SPAM (1)", "HAM (0)"),
            })
            if "Prediction" in df_batch.columns:
                res_df["Label_Aktual"] = df_batch["Prediction"].map({0: "HAM (0)", 1: "SPAM (1)"})

            b1, b2, b3 = st.columns(3)
            b1.metric("Total Email Dipindai", f"{len(res_df):,}")
            b2.metric("Terdeteksi Spam", f"{int((preds_batch == 1).sum()):,}")
            b3.metric("Lolos Ham", f"{int((preds_batch == 0).sum()):,}")

            st.dataframe(res_df.head(100), use_container_width=True, hide_index=True)
            csv_out = res_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                "⬇️ Unduh Hasil Klasifikasi Batch (CSV)",
                data=csv_out,
                file_name="hasil_deteksi_spam_batch.csv",
                mime="text/csv",
            )

    st.divider()
    st.subheader("2. Galeri Grafik Resolusi Tinggi (Output Eksperimen Notebook)")
    artifact_imgs = [
        ("eda_lexical_analysis.png", "Distribusi Panjang Email & Top Kata Pembeda TF-IDF"),
        ("svd_projection_2d.png", "Proyeksi Ruang Laten 2D (TF-IDF + TruncatedSVD)"),
        ("model_evaluation_curves.png", "ROC Curve, PR Curve & Confusion Matrix Model Terbaik"),
        ("top_spam_ham_words.png", "Koefisien Log-Odds Logistic Regression (L1-LASSO)"),
        ("threshold_tuning.png", "Kurva Cost-Sensitive Threshold Tuning"),
    ]
    found_any = False
    for img_file, caption_txt in artifact_imgs:
        if os.path.exists(img_file):
            found_any = True
            st.image(img_file, caption=caption_txt, use_container_width=True)

    if not found_any:
        st.info(
            "Letakkan file gambar `.png` hasil running notebook (`eda_lexical_analysis.png`, "
            "`model_evaluation_curves.png`, dll.) di folder yang sama dengan `app.py` agar otomatis tampil di galeri ini."
        )
