import streamlit as st
import joblib
import pandas as pd
import numpy as np
import plotly.express as px
from pathlib import Path

st.set_page_config(
    page_title="Student Performance Intelligence",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Locate the model file robustly from the app folder and current working folder.
APP_DIR = Path(__file__).resolve().parent
MODEL_NAME = "student_performance_model.pkl"
possible_paths = [APP_DIR / MODEL_NAME, Path.cwd() / MODEL_NAME]

# Also check one folder level below in case files were uploaded into a subfolder.
for base in {APP_DIR, Path.cwd()}:
    if base.exists():
        possible_paths.extend(base.glob(f"*/{MODEL_NAME}"))

MODEL_PATH = next((p.resolve() for p in possible_paths if p.is_file()), None)

# ---------- Load model artifact ----------
@st.cache_resource
def load_bundle(path):
    bundle = joblib.load(path)
    if not isinstance(bundle, dict) or "model" not in bundle:
        raise ValueError("Model file must be a dictionary containing the trained 'model'.")
    return bundle

if MODEL_PATH is None:
    st.error("Trained model file not found in the deployed app folder.")
    st.write("App folder:", str(APP_DIR))
    st.write("Files visible to the app:", sorted(p.name for p in APP_DIR.iterdir()))
    st.info("In GitHub, keep app.py and student_performance_model.pkl together in the repository root, on the main branch.")
    st.stop()

try:
    bundle = load_bundle(MODEL_PATH)
except Exception as exc:
    st.error(f"Could not load model: {exc}")
    st.stop()

model = bundle["model"]
feature_columns = bundle.get("feature_columns", [])
numeric_features = bundle.get("numeric_features", [])
categorical_features = bundle.get("categorical_features", [])
category_options = bundle.get("category_options", {})
defaults = bundle.get("defaults", {})
results_data = bundle.get("results", [])
cv_data = bundle.get("cross_validation", [])
dataset_stats = bundle.get("dataset_stats", {})
target_name = bundle.get("target_name", "G3")

if not feature_columns:
    st.error("The saved model bundle has no feature_columns. Re-run the Colab export cell.")
    st.stop()

# ---------- Premium theme ----------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Manrope:wght@500;600;700;800&display=swap');
:root { --ink:#eaf0ff; --muted:#9eacc5; --blue:#6387ff; }
html, body, [class*="css"] { font-family:'DM Sans',sans-serif; }
.stApp {
  background:
    radial-gradient(ellipse at 12% 0%, rgba(57,91,173,.27), transparent 36%),
    radial-gradient(ellipse at 95% 8%, rgba(31,157,183,.12), transparent 28%),
    #081225;
  color:var(--ink);
}
[data-testid="stSidebar"] {
  background:linear-gradient(180deg,#101e39,#0b1529);
  border-right:1px solid rgba(160,185,230,.13);
}
[data-testid="stSidebar"] * { color:#dce6fb; }
.block-container { padding-top:1.6rem; padding-bottom:3rem; max-width:1450px; }
.hero {
  padding:30px 34px; border-radius:24px;
  background:linear-gradient(115deg,rgba(48,83,166,.48),rgba(17,31,57,.92));
  border:1px solid rgba(160,185,230,.17);
  box-shadow:0 18px 55px rgba(0,0,0,.22); margin-bottom:22px;
}
.eyebrow { color:#6bd6e4; font-size:11px; letter-spacing:2px; font-weight:800; }
.hero h1 { font-family:Manrope,sans-serif; color:#f5f8ff; font-size:clamp(28px,4vw,42px); margin:9px 0 8px; }
.hero p { color:#bdcbe3; max-width:780px; margin:0; line-height:1.65; }
.metric {
  background:linear-gradient(145deg,#152847,#101c33);
  border:1px solid rgba(160,185,230,.14); border-radius:18px;
  padding:19px 20px; min-height:116px;
}
.metric-label { color:#94a5c2; text-transform:uppercase; letter-spacing:1px; font-size:11px; font-weight:800; }
.metric-value { color:#f4f7ff; font-family:Manrope,sans-serif; font-size:29px; font-weight:800; margin:8px 0 2px; }
.metric-hint { color:#8495b4; font-size:11px; }
.panel {
  background:linear-gradient(145deg,rgba(20,39,69,.96),rgba(13,26,47,.96));
  border:1px solid rgba(160,185,230,.14); border-radius:20px; padding:22px;
}
.section-title { font-family:Manrope,sans-serif; color:#f3f6ff; font-size:21px; font-weight:800; margin:2px 0 5px; }
.muted { color:#9eacc5; font-size:13px; line-height:1.6; }
div.stButton > button[kind="primary"] {
  background:linear-gradient(90deg,#416cf0,#6387ff); color:white;
  border:0; border-radius:12px; font-weight:800; min-height:3rem;
}
.stTabs [data-baseweb="tab-list"] { gap:8px; background:transparent; }
.stTabs [data-baseweb="tab"] { background:#132441; border:1px solid rgba(160,185,230,.12); border-radius:10px; color:#c8d5eb; padding:10px 16px; }
.stTabs [aria-selected="true"] { background:#315bd7 !important; color:white !important; }
div[data-testid="stMetric"] { background:#142644; padding:15px; border:1px solid rgba(160,185,230,.13); border-radius:15px; }
div[data-testid="stMetricLabel"] { color:#9eacc5; }
div[data-testid="stMetricValue"] { color:#f5f8ff; }
.note {
  background:rgba(37,73,128,.22); border:1px solid rgba(111,151,230,.2);
  border-radius:14px; padding:14px 16px; color:#c4d2e9; font-size:12px; line-height:1.6;
}
.result {
  background:linear-gradient(135deg,#18345a,#10213b);
  border:1px solid rgba(99,135,255,.4); border-radius:20px; padding:25px;
}
.result-number { font-family:Manrope,sans-serif; font-size:58px; font-weight:800; color:white; }
.result-number span { font-size:17px; color:#9eacc5; }
footer {visibility:hidden;}
</style>
""", unsafe_allow_html=True)

# ---------- Sidebar ----------
with st.sidebar:
    st.markdown("## 🎓 SPI")
    st.caption("STUDENT PERFORMANCE INTELLIGENCE")
    page = st.radio(
        "NAVIGATION",
        ["Overview", "Predict Student", "Model Analytics", "About Project"],
        label_visibility="visible"
    )
    st.markdown("---")
    st.caption("MACHINE LEARNING PROJECT")
    st.caption("UCI Student Performance · Mathematics")
    st.caption("Target: G3 (0–20)")

# ---------- Header ----------
st.markdown("""
<div class="hero">
  <div class="eyebrow">ACADEMIC ANALYTICS · MACHINE LEARNING</div>
  <h1>Student Performance Intelligence</h1>
  <p>Understand academic patterns, explore trained regression models, and estimate a student's final mathematics grade through a machine-learning prediction system.</p>
</div>
""", unsafe_allow_html=True)

model_count = len(results_data) if results_data else 1
student_count = dataset_stats.get("students", 395)

if page == "Overview":
    c1, c2, c3, c4 = st.columns(4)
    for col, label, value, hint in [
        (c1, "Students", f"{student_count:,}", "UCI mathematics dataset"),
        (c2, "Input features", str(len(feature_columns)), "Student profile variables"),
        (c3, "Models evaluated", str(model_count), "Saved experiment results"),
        (c4, "Prediction target", "G3 / 20", "Final mathematics grade"),
    ]:
        with col:
            st.markdown(f'<div class="metric"><div class="metric-label">{label}</div><div class="metric-value">{value}</div><div class="metric-hint">{hint}</div></div>', unsafe_allow_html=True)

    st.write("")
    left, right = st.columns([1.5, 1])
    with left:
        st.markdown('<div class="panel"><div class="section-title">Model performance snapshot</div><div class="muted">RMSE comparison · lower values indicate smaller prediction errors.</div>', unsafe_allow_html=True)
        if results_data:
            rdf = pd.DataFrame(results_data)
            metric_col = next((c for c in ["RMSE", "RMSE Score", "Root Mean Squared Error"] if c in rdf.columns), None)
            model_col = "Model" if "Model" in rdf.columns else rdf.columns[0]
            if metric_col:
                fig = px.bar(rdf.sort_values(metric_col), x=metric_col, y=model_col, orientation="h",
                             color=metric_col, color_continuous_scale=["#35c6d9", "#6387ff"])
                fig.update_layout(template="plotly_dark", height=390, paper_bgcolor="rgba(0,0,0,0)",
                                  plot_bgcolor="rgba(0,0,0,0)", font_color="#dce6fb",
                                  coloraxis_showscale=False, margin=dict(l=10,r=10,t=20,b=10))
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.dataframe(rdf, use_container_width=True, hide_index=True)
        else:
            st.info("Model comparison results will appear after exporting results_df from Colab.")
        st.markdown('</div>', unsafe_allow_html=True)
    with right:
        st.markdown("""
        <div class="panel">
          <div class="section-title">Project workflow</div>
          <p class="muted">A supervised regression pipeline that learns from historical student records.</p>
          <div class="note"><b>01 · Dataset</b><br>UCI Student Performance — Mathematics</div><br>
          <div class="note"><b>02 · Preparation</b><br>Cleaning, encoding and feature scaling</div><br>
          <div class="note"><b>03 · Learning</b><br>Six regression algorithms and model tuning</div><br>
          <div class="note"><b>04 · Prediction</b><br>Estimate final grade G3 from student inputs</div>
        </div>
        """, unsafe_allow_html=True)
    st.warning("Predictions are estimates for educational exploration. Do not use them as the sole basis for decisions about a student.")

elif page == "Predict Student":
    st.markdown("<div class='section-title'>Student prediction workspace</div><div class='muted'>Enter the student's profile. Input choices and defaults are based on the training dataset.</div>", unsafe_allow_html=True)
    st.write("")
    with st.form("student_prediction_form"):
        values = {}
        numeric_cols = [c for c in feature_columns if c in numeric_features]
        categorical_cols = [c for c in feature_columns if c in categorical_features]
        ncols = st.columns(3)
        for i, col in enumerate(numeric_cols):
            with ncols[i % 3]:
                default = defaults.get(col, 0)
                try:
                    default = float(default)
                except Exception:
                    default = 0.0
                values[col] = st.number_input(col.replace("_", " ").title(), value=default, key=f"num_{col}")
        st.markdown("#### Student and family profile")
        ccols = st.columns(3)
        for i, col in enumerate(categorical_cols):
            choices = category_options.get(col, [])
            with ccols[i % 3]:
                if choices:
                    default = defaults.get(col, choices[0])
                    index = choices.index(default) if default in choices else 0
                    values[col] = st.selectbox(col.replace("_", " ").title(), choices, index=index, key=f"cat_{col}")
                else:
                    values[col] = st.text_input(col.replace("_", " ").title(), value=str(defaults.get(col, "")), key=f"txt_{col}")
        submitted = st.form_submit_button("Generate student prediction  →", type="primary", use_container_width=True)

    if submitted:
        row = pd.DataFrame([{col: values[col] for col in feature_columns}])
        prediction = float(np.asarray(model.predict(row)).reshape(-1)[0])
        prediction = float(np.clip(prediction, 0, 20))
        if prediction >= 16:
            category, advice, color = "High predicted performance", "Encourage consistency and continued engagement.", "#35c6a0"
        elif prediction >= 10:
            category, advice, color = "Moderate predicted performance", "A structured revision plan and regular feedback may help.", "#f0bd55"
        else:
            category, advice, color = "Additional academic support may help", "Consider supportive tutoring and regular progress reviews.", "#ff8585"
        st.markdown(f"""
        <div class="result">
          <div class="eyebrow">MODEL ESTIMATE · FINAL MATHEMATICS GRADE</div>
          <div class="result-number">{prediction:.1f}<span> / 20</span></div>
          <h3 style="color:{color};">{category}</h3>
          <p style="color:#c5d2e8;">{advice}</p>
          <div class="muted">This is a statistical estimate from historical records, not a guaranteed result or a diagnosis of student ability.</div>
        </div>
        """, unsafe_allow_html=True)

elif page == "Model Analytics":
    st.markdown('<div class="section-title">Model analytics & evaluation</div><div class="muted">Actual metrics saved from your Colab training and testing experiments.</div>', unsafe_allow_html=True)
    if results_data:
        rdf = pd.DataFrame(results_data)
        st.dataframe(rdf, use_container_width=True, hide_index=True)
        numeric_metric = next((c for c in ["R2 Score", "R² Score", "R2"] if c in rdf.columns), None)
        if numeric_metric:
            model_col = "Model" if "Model" in rdf.columns else rdf.columns[0]
            fig = px.bar(rdf, x=model_col, y=numeric_metric, color=numeric_metric,
                         color_continuous_scale=["#f0bd55", "#35c6a0"])
            fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)",
                              plot_bgcolor="rgba(0,0,0,0)", font_color="#dce6fb",
                              coloraxis_showscale=False)
            st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("No comparison table was found in the saved artifact. Re-run the Colab export cell after creating results_df.")
    if cv_data:
        st.markdown("#### Cross-validation results")
        st.dataframe(pd.DataFrame(cv_data), use_container_width=True, hide_index=True)
    else:
        st.caption("Cross-validation results were not included in the model bundle.")

else:
    st.markdown('<div class="section-title">About this project</div>', unsafe_allow_html=True)
    st.markdown("""
    <div class="panel">
      <h3>Student Performance Prediction System</h3>
      <p class="muted">This academic project uses supervised machine learning to estimate final mathematics grade (G3) using student and family attributes from the UCI Student Performance dataset.</p>
      <div class="note"><b>Algorithms evaluated</b><br>Linear Regression · Decision Tree · Random Forest · Support Vector Regression · K-Nearest Neighbors · Gradient Boosting</div><br>
      <div class="note"><b>Evaluation</b><br>R² · MAE · MSE · RMSE · K-Fold Cross Validation · Hyperparameter Tuning</div><br>
      <div class="note"><b>Experiment design</b><br>G1 and G2 are excluded from predictors in this version to estimate performance without earlier exam grades.</div>
      <p class="muted">Dataset context is limited to the source population. Predictions may not generalize to other schools, subjects or countries. Use this tool for learning and supportive discussion, not high-stakes student decisions.</p>
    </div>
    """, unsafe_allow_html=True)

st.markdown("<div style='text-align:center;color:#8293b2;font-size:11px;padding:28px 0 8px;'>STUDENT PERFORMANCE INTELLIGENCE · ACADEMIC MACHINE LEARNING PROJECT</div>", unsafe_allow_html=True)
