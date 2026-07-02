"""
Heart Disease Prediction — Streamlit App
"""

import streamlit as st
import pandas as pd
import numpy as np
import pickle, os
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import plotly.graph_objects as go
import plotly.express as px
from sklearn.metrics import (confusion_matrix, roc_curve, roc_auc_score,
                             accuracy_score, precision_score, recall_score, f1_score)

# ─── Page Config ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Heart Disease Predictor",
    page_icon="🫀",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─── CSS ─────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
  /* ---- global ---- */
  [data-testid="stAppViewContainer"] { background: #0f1117; }
  [data-testid="stSidebar"] { background: #161b27; border-right: 1px solid #1e2535; }
  h1,h2,h3,h4,h5,h6,p,label,div { color: #e8eaf0 !important; }

  /* ---- metric cards ---- */
  .metric-card {
    background: #161b27;
    border: 1px solid #1e2535;
    border-radius: 12px;
    padding: 20px 24px;
    text-align: center;
    margin-bottom: 12px;
  }
  .metric-card .value { font-size: 2rem; font-weight: 700; color: #e05c6a !important; }
  .metric-card .label { font-size: 0.8rem; color: #8892a4 !important; letter-spacing: .05em; text-transform: uppercase; }

  /* ---- risk badge ---- */
  .risk-high { background:#3d1a1e; border:1px solid #e05c6a; border-radius:12px; padding:20px; text-align:center; }
  .risk-low  { background:#0d2e1f; border:1px solid #34c77b; border-radius:12px; padding:20px; text-align:center; }
  .risk-title { font-size:1.6rem; font-weight:800; margin-bottom:6px; }
  .risk-pct   { font-size:3.2rem; font-weight:900; }
  .risk-sub   { font-size:.85rem; color:#8892a4 !important; margin-top:4px; }

  /* ---- section header ---- */
  .section-header {
    border-left: 3px solid #e05c6a;
    padding-left: 12px;
    margin: 28px 0 14px;
    font-size: 1.1rem;
    font-weight: 700;
    letter-spacing: .04em;
    text-transform: uppercase;
  }

  /* ---- stButton ---- */
  div.stButton > button {
    background: #e05c6a;
    color: #ffffff !important;
    font-weight: 700;
    font-size: 1rem;
    border: none;
    border-radius: 8px;
    width: 100%;
    padding: 14px 0;
    transition: background .2s;
  }
  div.stButton > button:hover { background: #c94a58; }

  /* ---- slider / number input ---- */
  [data-baseweb="slider"] .bx--slider__track { background:#1e2535; }

  /* ---- SELECTBOX FIX: selected value display ---- */
  [data-baseweb="select"] > div {
    background: #1e2535 !important;
    border-color: #2a3245 !important;
    color: #e8eaf0 !important;
  }
  /* The text inside the select box (selected value) */
  [data-baseweb="select"] > div > div,
  [data-baseweb="select"] > div > div > div,
  [data-baseweb="select"] span {
    color: #e8eaf0 !important;
    background: #1e2535 !important;
  }

  /* ---- DROPDOWN POPUP: the list that opens ---- */
  [data-baseweb="popover"],
  [data-baseweb="menu"],
  ul[role="listbox"] {
    background-color: #1e2535 !important;
    border: 1px solid #2a3245 !important;
  }

  /* ---- Each option item ---- */
  li[role="option"] {
    background-color: #1e2535 !important;
    color: #e8eaf0 !important;
  }

  /* ---- Hovered option ---- */
  li[role="option"]:hover,
  li[role="option"]:focus {
    background-color: #2a3a55 !important;
    color: #ffffff !important;
  }

  /* ---- Currently selected option (the highlighted one) ---- */
  li[role="option"][aria-selected="true"] {
    background-color: #3a1a2e !important;
    color: #e05c6a !important;
  }

  /* ---- Fix light pink/white highlight Streamlit injects on selected item ---- */
  [data-baseweb="menu"] [aria-selected="true"],
  [data-baseweb="menu"] [aria-selected="true"] *,
  [data-baseweb="menu"] .highlighted,
  [data-baseweb="menu"] [class*="selected"],
  [data-baseweb="menu"] [class*="highlight"] {
    background-color: #3a1a2e !important;
    color: #e05c6a !important;
  }

  /* ---- Override any inline light backgrounds Streamlit injects ---- */
  ul[role="listbox"] li {
    background-color: #1e2535 !important;
    color: #e8eaf0 !important;
  }
  ul[role="listbox"] li[aria-selected="true"] {
    background-color: #3a1a2e !important;
    color: #e05c6a !important;
  }

  /* ---- tabs ---- */
  button[data-baseweb="tab"] { color:#8892a4 !important; }
  button[data-baseweb="tab"][aria-selected="true"] { color:#e05c6a !important; border-bottom: 2px solid #e05c6a; }

  /* ---- hide streamlit branding ---- */
  #MainMenu, footer, header { visibility: hidden; }
</style>
""", unsafe_allow_html=True)

# ─── Load Models ─────────────────────────────────────────────────────────────
BASE = os.path.dirname(__file__)

@st.cache_resource
def load_artifacts():
    with open(os.path.join(BASE, 'models/model.pkl'),   'rb') as f: model  = pickle.load(f)
    with open(os.path.join(BASE, 'models/scaler.pkl'),  'rb') as f: scaler = pickle.load(f)
    with open(os.path.join(BASE, 'models/results.pkl'), 'rb') as f: results= pickle.load(f)
    with open(os.path.join(BASE, 'models/meta.pkl'),    'rb') as f: meta   = pickle.load(f)
    return model, scaler, results, meta

model, scaler, all_results, meta = load_artifacts()

# ─── Helpers ─────────────────────────────────────────────────────────────────
FEATURE_INFO = {
    'age':      ('Age',                     'years', 29, 77,  54),
    'sex':      ('Sex',                     None,    0,  1,   1),
    'cp':       ('Chest Pain Type',         None,    0,  3,   1),
    'trestbps': ('Resting Blood Pressure',  'mmHg',  94, 200, 130),
    'chol':     ('Serum Cholesterol',       'mg/dl', 126,564, 246),
    'fbs':      ('Fasting Blood Sugar>120', None,    0,  1,   0),
    'restecg':  ('Resting ECG Result',      None,    0,  2,   1),
    'thalach':  ('Max Heart Rate Achieved', 'bpm',   71, 202, 150),
    'exang':    ('Exercise-Induced Angina', None,    0,  1,   0),
    'oldpeak':  ('ST Depression (Oldpeak)', '',      0.0,6.2,1.0),
    'slope':    ('Slope of Peak ST',        None,    0,  2,   1),
    'ca':       ('# Major Vessels (0-3)',   '',      0,  3,   0),
    'thal':     ('Thalassemia',             None,    0,  2,   1),
}

LABEL_MAPS = {
    'sex':     {0: 'Female', 1: 'Male'},
    'cp':      {0: 'Typical Angina', 1: 'Atypical Angina', 2: 'Non-anginal', 3: 'Asymptomatic'},
    'fbs':     {0: 'No (≤120 mg/dl)', 1: 'Yes (>120 mg/dl)'},
    'restecg': {0: 'Normal', 1: 'ST-T Abnormality', 2: 'LV Hypertrophy'},
    'exang':   {0: 'No', 1: 'Yes'},
    'slope':   {0: 'Upsloping', 1: 'Flat', 2: 'Downsloping'},
    'thal':    {0: 'Normal', 1: 'Fixed Defect', 2: 'Reversible Defect'},
}

DARK = '#0f1117'
RED  = '#e05c6a'
GRN  = '#34c77b'
GRID = '#1e2535'

def dark_fig(w=7, h=4):
    fig, ax = plt.subplots(figsize=(w, h))
    fig.patch.set_facecolor(DARK)
    ax.set_facecolor(DARK)
    for spine in ax.spines.values(): spine.set_color(GRID)
    ax.tick_params(colors='#8892a4')
    ax.xaxis.label.set_color('#8892a4')
    ax.yaxis.label.set_color('#8892a4')
    ax.title.set_color('#e8eaf0')
    return fig, ax

# ─── Sidebar — Input Form ─────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🫀 Patient Data Entry")
    st.markdown("---")

    input_values = {}
    for feat, (label, unit, lo, hi, default) in FEATURE_INFO.items():
        if feat in LABEL_MAPS:
            opts   = LABEL_MAPS[feat]
            choice = st.selectbox(label, options=list(opts.keys()),
                                  format_func=lambda k, o=opts: o[k],
                                  index=default)
            input_values[feat] = choice
        elif feat == 'oldpeak':
            input_values[feat] = st.slider(label, min_value=0.0, max_value=6.2,
                                           value=float(default), step=0.1)
        else:
            suffix = f" ({unit})" if unit else ""
            input_values[feat] = st.slider(f"{label}{suffix}",
                                           min_value=int(lo), max_value=int(hi),
                                           value=int(default))

    st.markdown("---")
    predict_btn = st.button("🔍  Run Prediction")

# ─── Main Content ─────────────────────────────────────────────────────────────
st.markdown("# 🫀 Heart Disease Prediction")
st.markdown("*Machine Learning–powered cardiovascular risk assessment*")
st.markdown("---")

tab1, tab2, tab3 = st.tabs(["🏠  Prediction", "📊  Model Evaluation", "📖  About"])

# ══════════════════════════════════════════════════════════════════════════════
# TAB 1 — PREDICTION
# ══════════════════════════════════════════════════════════════════════════════
with tab1:
    col_left, col_right = st.columns([1.1, 1], gap="large")

    # ── Left: Patient Summary ──
    with col_left:
        st.markdown('<div class="section-header">Patient Profile</div>', unsafe_allow_html=True)
        df_input = pd.DataFrame([input_values])

        # Pretty display table
        display_rows = []
        for feat, val in input_values.items():
            label, unit, *_ = FEATURE_INFO[feat]
            disp_val = LABEL_MAPS[feat][val] if feat in LABEL_MAPS else (
                       f"{val} {unit}" if unit else str(val))
            display_rows.append({'Feature': label, 'Value': disp_val})

        disp_df = pd.DataFrame(display_rows)
        st.dataframe(disp_df, use_container_width=True, hide_index=True,
                     height=460)

    # ── Right: Result ──
    with col_right:
        st.markdown('<div class="section-header">Prediction Result</div>', unsafe_allow_html=True)

        if predict_btn:
            X_in = df_input.copy()
            if meta['needs_scaling']:
                X_in_sc = scaler.transform(X_in)
            else:
                X_in_sc = X_in.values

            prob  = model.predict_proba(X_in_sc)[0][1]
            label = model.predict(X_in_sc)[0]
            pct   = prob * 100

            if label == 1:
                st.markdown(f"""
                <div class="risk-high">
                  <div class="risk-title" style="color:#e05c6a;">⚠️ High Risk Detected</div>
                  <div class="risk-pct"  style="color:#e05c6a;">{pct:.1f}%</div>
                  <div class="risk-sub">Probability of Heart Disease</div>
                </div>""", unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="risk-low">
                  <div class="risk-title" style="color:#34c77b;">✅ Low Risk</div>
                  <div class="risk-pct"  style="color:#34c77b;">{pct:.1f}%</div>
                  <div class="risk-sub">Probability of Heart Disease</div>
                </div>""", unsafe_allow_html=True)

            # Gauge chart
            st.markdown("####")
            fig_g = go.Figure(go.Indicator(
                mode="gauge+number",
                value=pct,
                number={'suffix': '%', 'font': {'size': 32, 'color': '#e8eaf0'}},
                gauge={
                    'axis': {'range': [0, 100], 'tickcolor': '#8892a4',
                             'tickfont': {'color': '#8892a4'}},
                    'bar':  {'color': RED if label == 1 else GRN, 'thickness': .28},
                    'bgcolor': DARK,
                    'bordercolor': GRID,
                    'steps': [
                        {'range': [0,  40], 'color': '#0d2e1f'},
                        {'range': [40, 70], 'color': '#2e2a0d'},
                        {'range': [70, 100],'color': '#3d1a1e'},
                    ],
                    'threshold': {'line': {'color': '#fff', 'width': 2}, 'value': 50}
                },
                title={'text': "Risk Score", 'font': {'color': '#8892a4', 'size': 14}}
            ))
            fig_g.update_layout(
                paper_bgcolor=DARK, plot_bgcolor=DARK,
                height=250, margin=dict(t=40, b=10, l=20, r=20)
            )
            st.plotly_chart(fig_g, use_container_width=True)

            # Key risk factors
            if hasattr(model, 'feature_importances_'):
                st.markdown('<div class="section-header">Top Risk Factors</div>', unsafe_allow_html=True)
                imp   = model.feature_importances_
                feats = meta['feature_names']
                top5  = sorted(zip(feats, imp), key=lambda x: -x[1])[:5]
                labels_top = [FEATURE_INFO[f][0] for f, _ in top5]
                vals_top   = [v for _, v in top5]

                fig_h = go.Figure(go.Bar(
                    x=vals_top[::-1], y=labels_top[::-1],
                    orientation='h',
                    marker_color=[RED]*5,
                    text=[f"{v:.3f}" for v in vals_top[::-1]],
                    textposition='outside',
                    textfont={'color': '#8892a4', 'size': 11}
                ))
                fig_h.update_layout(
                    paper_bgcolor=DARK, plot_bgcolor=DARK,
                    height=210, margin=dict(t=10, b=10, l=0, r=60),
                    xaxis={'color':'#8892a4', 'gridcolor':GRID},
                    yaxis={'color':'#8892a4'}
                )
                st.plotly_chart(fig_h, use_container_width=True)

            st.info("⚕️ **Disclaimer:** This tool is for educational purposes only. Always consult a qualified cardiologist for clinical decisions.", icon="ℹ️")

        else:
            st.markdown("""
            <div style="background:#161b27;border:1px dashed #2a3245;border-radius:12px;
                        padding:60px 30px;text-align:center;margin-top:20px;">
              <div style="font-size:3rem;">🫀</div>
              <div style="font-size:1.1rem;color:#8892a4;margin-top:12px;">
                Fill in patient details on the left,<br>then click <strong style="color:#e05c6a;">Run Prediction</strong>
              </div>
            </div>""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# TAB 2 — MODEL EVALUATION
# ══════════════════════════════════════════════════════════════════════════════
with tab2:
    st.markdown('<div class="section-header">Model Comparison</div>', unsafe_allow_html=True)

    # Metrics table
    rows = []
    for name, res in all_results.items():
        rows.append({
            'Model': name,
            'Accuracy':  f"{res['accuracy']*100:.2f}%",
            'AUC-ROC':   f"{res['auc']:.4f}",
            'CV Score':  f"{res['cv']*100:.2f}%",
            'Best ✓':    '⭐' if name == meta['best_name'] else ''
        })
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    # ── Metrics bar chart ──
    st.markdown('<div class="section-header">Accuracy vs AUC Comparison</div>', unsafe_allow_html=True)
    model_names = list(all_results.keys())
    accs  = [all_results[n]['accuracy'] for n in model_names]
    aucs  = [all_results[n]['auc']      for n in model_names]

    fig_bar = go.Figure(data=[
        go.Bar(name='Accuracy', x=model_names, y=accs,
               marker_color=RED, text=[f"{v:.3f}" for v in accs],
               textposition='outside', textfont={'color':'#e8eaf0'}),
        go.Bar(name='AUC-ROC',  x=model_names, y=aucs,
               marker_color='#4a9eff', text=[f"{v:.3f}" for v in aucs],
               textposition='outside', textfont={'color':'#e8eaf0'}),
    ])
    fig_bar.update_layout(
        barmode='group', paper_bgcolor=DARK, plot_bgcolor=DARK,
        legend={'font':{'color':'#8892a4'},'bgcolor':DARK},
        xaxis={'color':'#8892a4','gridcolor':GRID,'tickfont':{'color':'#8892a4'}},
        yaxis={'color':'#8892a4','gridcolor':GRID,'range':[0,1.1]},
        height=320, margin=dict(t=20,b=20)
    )
    st.plotly_chart(fig_bar, use_container_width=True)

    col_a, col_b = st.columns(2, gap="medium")

    # ── Confusion Matrix ──
    with col_a:
        st.markdown('<div class="section-header">Confusion Matrix</div>', unsafe_allow_html=True)
        best_res = all_results[meta['best_name']]
        # Load test labels from dataset
        df_full = pd.read_csv(os.path.join(BASE, 'heart.csv'))
        from sklearn.model_selection import train_test_split as tts
        X_all = df_full.drop('target', axis=1)
        y_all = df_full['target']
        _, X_te, _, y_te = tts(X_all, y_all, test_size=.2, random_state=42, stratify=y_all)
        if meta['needs_scaling']:
            X_te_use = scaler.transform(X_te)
        else:
            X_te_use = X_te.values
        preds_best = model.predict(X_te_use)
        cm = confusion_matrix(y_te, preds_best)

        fig_cm, ax_cm = dark_fig(5, 4)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Reds',
                    linewidths=1, linecolor=DARK,
                    annot_kws={'size': 18, 'color': 'white'},
                    cbar_kws={'shrink': .7},
                    xticklabels=['No Disease','Disease'],
                    yticklabels=['No Disease','Disease'], ax=ax_cm)
        ax_cm.set_xlabel('Predicted', color='#8892a4')
        ax_cm.set_ylabel('Actual', color='#8892a4')
        ax_cm.tick_params(colors='#8892a4', labelsize=10)
        ax_cm.set_title(f'Confusion Matrix — {meta["best_name"]}', color='#e8eaf0', pad=12)
        fig_cm.tight_layout()
        st.pyplot(fig_cm, transparent=True)

    # ── ROC Curve ──
    with col_b:
        st.markdown('<div class="section-header">ROC Curves</div>', unsafe_allow_html=True)
        fig_roc, ax_roc = dark_fig(5, 4)
        colors_roc = [RED, '#4a9eff', GRN, '#f5a623']
        for (name, res), c in zip(all_results.items(), colors_roc):
            fpr, tpr, _ = roc_curve(y_te, res['proba'])
            ax_roc.plot(fpr, tpr, color=c, lw=2,
                        label=f"{name} (AUC={res['auc']:.3f})")
        ax_roc.plot([0,1],[0,1],'--', color='#3a4455', lw=1)
        ax_roc.set_xlabel('False Positive Rate')
        ax_roc.set_ylabel('True Positive Rate')
        ax_roc.set_title('ROC Curves — All Models', color='#e8eaf0', pad=12)
        ax_roc.legend(fontsize=8, labelcolor='#8892a4',
                      facecolor='#161b27', edgecolor=GRID)
        ax_roc.grid(True, color=GRID, alpha=.5)
        fig_roc.tight_layout()
        st.pyplot(fig_roc, transparent=True)

    # ── Classification Report ──
    st.markdown('<div class="section-header">Detailed Classification Report</div>', unsafe_allow_html=True)
    c1,c2,c3,c4 = st.columns(4)
    acc_v = accuracy_score(y_te, preds_best)
    pre_v = precision_score(y_te, preds_best)
    rec_v = recall_score(y_te, preds_best)
    f1_v  = f1_score(y_te, preds_best)
    for col, lbl, val in zip([c1,c2,c3,c4],
                              ['Accuracy','Precision','Recall','F1-Score'],
                              [acc_v, pre_v, rec_v, f1_v]):
        with col:
            st.markdown(f"""<div class="metric-card">
              <div class="value">{val*100:.1f}%</div>
              <div class="label">{lbl}</div>
            </div>""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# TAB 3 — ABOUT
# ══════════════════════════════════════════════════════════════════════════════
with tab3:
    st.markdown("""
    ## About This Project

    ### 🎯 Objective
    This project predicts the likelihood of **heart disease** in a patient using clinical
    diagnostic features and supervised machine learning algorithms.

    ### 📋 Dataset Features

    | Feature | Description |
    |---------|-------------|
    | Age | Age of the patient (years) |
    | Sex | 0 = Female, 1 = Male |
    | Chest Pain Type | 0=Typical Angina, 1=Atypical, 2=Non-anginal, 3=Asymptomatic |
    | Resting BP | Resting blood pressure (mmHg) |
    | Cholesterol | Serum cholesterol (mg/dl) |
    | Fasting Blood Sugar | >120 mg/dl: 1=True, 0=False |
    | Resting ECG | 0=Normal, 1=ST-T abnormality, 2=LV Hypertrophy |
    | Max Heart Rate | Maximum heart rate achieved (bpm) |
    | Exercise Angina | Exercise-induced angina (1=Yes, 0=No) |
    | Oldpeak | ST depression induced by exercise |
    | Slope | Slope of peak exercise ST segment |
    | # Vessels (CA) | Number of major vessels colored by fluoroscopy (0–3) |
    | Thalassemia | 0=Normal, 1=Fixed defect, 2=Reversible defect |
    | **Target** | **1 = Heart Disease Present, 0 = Absent** |

    ### 🤖 Models Trained
    - **Random Forest** — ensemble of decision trees
    - **Gradient Boosting** — sequential boosting ensemble
    - **Logistic Regression** — linear probabilistic model
    - **SVM (RBF kernel)** — support vector classifier

    ### 🏆 Best Model Selection
    The best model is automatically selected based on **AUC-ROC score** using 5-fold
    cross-validation to prevent overfitting.

    ### ⚕️ Disclaimer
    > This application is built for **academic / educational purposes only**.
    > It should **not** be used as a substitute for professional medical advice,
    > diagnosis, or treatment. Always consult a qualified cardiologist.

    ---
    *Built with Python · Scikit-learn · Streamlit · Plotly · Seaborn*
    """)