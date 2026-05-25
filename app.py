import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report
)
import warnings
warnings.filterwarnings("ignore")

#  Page Config 
st.set_page_config(
    page_title="KNN DDoS Detection",
    page_icon="",
    layout="wide",
    initial_sidebar_state="expanded",
)

#  Global CSS 
st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@300;400;500;600;700&family=Share+Tech+Mono&display=swap');

  :root {
    --bg:        #050a0f;
    --bg2:       #070d14;
    --bg3:       #0b1520;
    --border:    #0f2235;
    --border2:   #163348;
    --accent:    #00c8ff;
    --accent2:   #0090cc;
    --danger:    #ff3e3e;
    --danger2:   #c42020;
    --safe:      #00e676;
    --safe2:     #009e47;
    --text:      #c8dae8;
    --text2:     #6a8fa8;
    --text3:     #3a5870;
    --yellow:    #ffd740;
    --mono:      'Share Tech Mono', monospace;
    --sans:      'Space Grotesk', sans-serif;
  }

  html, body, [class*="css"] {
    font-family: var(--sans);
    background-color: var(--bg);
    color: var(--text);
  }
  .stApp { background-color: var(--bg); }

  /*  Sidebar  */
  [data-testid="stSidebar"] {
    background: linear-gradient(180deg, #040c14 0%, #050a0f 100%) !important;
    border-right: 1px solid var(--border2) !important;
  }
  [data-testid="stSidebar"] * { color: var(--text) !important; }

  /*  Remove default padding  */
  .block-container { padding-top: 1.2rem !important; padding-bottom: 2rem; }
  #MainMenu, footer, header { visibility: hidden; }

  /*  Scrollbar  */
  ::-webkit-scrollbar { width: 5px; height: 5px; }
  ::-webkit-scrollbar-track { background: var(--bg); }
  ::-webkit-scrollbar-thumb { background: var(--border2); border-radius: 3px; }

  /*  Force dataframe/table visibility  */
  [data-testid="stDataFrame"] > div { min-height: 60px !important; }
  [data-testid="stDataFrame"] iframe {
    display: block !important;
    visibility: visible !important;
    min-height: 200px !important;
  }
  .dvn-scroller { overflow: auto !important; }
  .stDataFrame [class*="dataframe"] * { visibility: visible !important; }

  /*  Page header  */
  .page-header {
    padding: 0.5rem 0 1.2rem 0;
    margin-bottom: 1.5rem;
    border-bottom: 1px solid var(--border2);
  }
  .page-title {
    font-size: 1.55rem;
    font-weight: 700;
    color: #e4f0f8;
    letter-spacing: -0.02em;
  }
  .page-subtitle {
    font-size: 0.8rem;
    color: var(--text2);
    margin-top: 0.25rem;
    font-family: var(--mono);
    letter-spacing: 0.04em;
  }

  /*  Metric card  */
  .metric-card {
    background: var(--bg3);
    border: 1px solid var(--border2);
    border-radius: 10px;
    padding: 1.2rem 1.4rem;
    position: relative;
    overflow: hidden;
  }
  .metric-card::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 2px;
    background: linear-gradient(90deg, transparent, var(--accent), transparent);
    opacity: 0.4;
  }
  .metric-label {
    font-size: 0.68rem;
    font-weight: 600;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: var(--text2);
    margin-bottom: 0.5rem;
    font-family: var(--mono);
  }
  .metric-value {
    font-size: 1.9rem;
    font-weight: 700;
    color: var(--text);
    font-variant-numeric: tabular-nums;
    line-height: 1;
    font-family: var(--mono);
  }
  .metric-sub {
    font-size: 0.72rem;
    color: var(--text3);
    margin-top: 0.4rem;
    font-family: var(--mono);
  }

  /*  Alert cards  */
  .alert-attack {
    background: linear-gradient(135deg, #1a0505 0%, #0f0202 100%);
    border: 1px solid #5a1010;
    border-left: 3px solid var(--danger);
    border-radius: 10px;
    padding: 1.2rem 1.5rem;
  }
  .alert-normal {
    background: linear-gradient(135deg, #021a08 0%, #010f04 100%);
    border: 1px solid #0a4a1a;
    border-left: 3px solid var(--safe);
    border-radius: 10px;
    padding: 1.2rem 1.5rem;
  }
  .alert-title { font-size: 0.65rem; letter-spacing: 0.12em; text-transform: uppercase; font-family: var(--mono); opacity: 0.6; margin-bottom: 0.3rem; }
  .alert-body { font-size: 1rem; font-weight: 600; }

  /*  Info box  */
  .info-box {
    background: var(--bg3);
    border: 1px solid var(--border2);
    border-radius: 10px;
    padding: 1rem 1.3rem;
  }

  /*  Section divider  */
  .divider { border: none; border-top: 1px solid var(--border); margin: 1.5rem 0; }

  /*  Buttons  */
  .stButton > button {
    background: linear-gradient(135deg, #0a2a40 0%, #061820 100%);
    color: var(--accent);
    border: 1px solid var(--accent2);
    border-radius: 7px;
    font-family: var(--mono);
    font-weight: 500;
    font-size: 0.85rem;
    letter-spacing: 0.06em;
    padding: 0.55rem 1.5rem;
    transition: all 0.2s;
    width: 100%;
    text-transform: uppercase;
  }
  .stButton > button:hover {
    background: linear-gradient(135deg, #0e3a55 0%, #09243a 100%);
    border-color: var(--accent);
    box-shadow: 0 0 15px rgba(0, 200, 255, 0.2);
  }

  /*  File uploader  */
  [data-testid="stFileUploader"] {
    background: var(--bg3);
    border: 1px dashed var(--border2);
    border-radius: 10px;
    padding: 0.8rem;
  }

  /*  Select / Slider  */
  .stSelectbox [data-baseweb="select"] > div {
    background: var(--bg3) !important;
    border-color: var(--border2) !important;
    color: var(--text) !important;
  }

  /*  Tables  */
  .stDataFrame { border: 1px solid var(--border2); border-radius: 8px; overflow: hidden; }
  [data-testid="stDataFrameResizable"] {
    background-color: var(--bg2) !important;
  }

  /*  Alert  */
  .stAlert {
    background: var(--bg3) !important;
    border: 1px solid var(--border2) !important;
    color: var(--text) !important;
    border-radius: 8px !important;
  }

  /*  Hero banner  */
  .hero-banner {
    background: linear-gradient(135deg, #070f1a 0%, #0a1624 50%, #060d17 100%);
    border: 1px solid var(--border2);
    border-radius: 14px;
    padding: 2rem 2.5rem;
    margin-bottom: 1.5rem;
    position: relative;
    overflow: hidden;
  }
  .hero-banner::before {
    content: '';
    position: absolute;
    top: -50%;
    right: -10%;
    width: 400px;
    height: 400px;
    background: radial-gradient(circle, rgba(0,200,255,0.04) 0%, transparent 70%);
  }
  .hero-tag {
    display: inline-block;
    background: rgba(0,200,255,0.08);
    border: 1px solid rgba(0,200,255,0.2);
    color: var(--accent);
    font-family: var(--mono);
    font-size: 0.7rem;
    letter-spacing: 0.1em;
    padding: 0.2rem 0.7rem;
    border-radius: 4px;
    text-transform: uppercase;
    margin-bottom: 0.8rem;
  }
  .hero-title {
    font-size: 1.8rem;
    font-weight: 700;
    color: #e8f4ff;
    letter-spacing: -0.025em;
    line-height: 1.2;
    margin-bottom: 0.5rem;
  }
  .hero-desc {
    font-size: 0.85rem;
    color: var(--text2);
    line-height: 1.6;
    max-width: 600px;
  }

  /*  Step guide  */
  .step-row {
    display: flex;
    align-items: flex-start;
    gap: 1rem;
    padding: 0.9rem 0;
    border-bottom: 1px solid var(--border);
  }
  .step-row:last-child { border-bottom: none; }
  .step-num {
    width: 28px;
    height: 28px;
    border-radius: 50%;
    background: rgba(0,200,255,0.08);
    border: 1px solid rgba(0,200,255,0.25);
    color: var(--accent);
    font-family: var(--mono);
    font-size: 0.78rem;
    font-weight: 600;
    display: flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
    margin-top: 2px;
  }
  .step-title { font-size: 0.88rem; font-weight: 600; color: #ddeeff; margin-bottom: 0.2rem; }
  .step-desc { font-size: 0.78rem; color: var(--text2); line-height: 1.5; }

  /*  Sidebar brand  */
  .sidebar-brand {
    padding: 1.2rem 0.5rem 1.5rem 0.5rem;
    border-bottom: 1px solid var(--border2);
    margin-bottom: 1rem;
  }
  .brand-shield {
    font-size: 1.5rem;
    margin-bottom: 0.5rem;
  }
  .brand-title {
    font-size: 0.95rem;
    font-weight: 700;
    color: #e8f4ff;
    letter-spacing: 0.01em;
  }
  .brand-sub {
    font-size: 0.68rem;
    color: var(--text3);
    letter-spacing: 0.08em;
    text-transform: uppercase;
    margin-top: 0.2rem;
    font-family: var(--mono);
  }

  /*  stat pill  */
  .stat-pill {
    display: inline-flex;
    align-items: center;
    gap: 0.4rem;
    background: var(--bg3);
    border: 1px solid var(--border2);
    border-radius: 20px;
    padding: 0.3rem 0.8rem;
    font-size: 0.75rem;
    color: var(--text2);
    font-family: var(--mono);
  }
  .stat-dot { width: 6px; height: 6px; border-radius: 50%; }

  /*  summary grid  */
  .summary-grid {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 0.5rem;
    background: var(--bg3);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 1.2rem;
  }
  .summary-item {}
  .summary-key { font-size: 0.65rem; color: var(--text3); text-transform: uppercase; letter-spacing: 0.08em; font-family: var(--mono); }
  .summary-val { font-size: 0.9rem; color: var(--text); font-weight: 600; margin-top: 0.1rem; }
</style>
""", unsafe_allow_html=True)


#  Session State 
def init_state():
    defaults = {
        "page": "Dashboard",
        "df": None,
        "dataset_filename": None,
        "model": None,
        "scaler": None,
        "X_test": None,
        "y_test": None,
        "y_pred": None,
        "accuracy": None,
        "precision": None,
        "recall": None,
        "f1": None,
        "cm": None,
        "df_result": None,
        "trained": False,
        "k_value": 5,
        "test_size": 0.2,
        "feature_cols": None,
        "metric_opt": "euclidean",
        "weight_opt": "uniform",
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

init_state()


#  Plotly Theme 
PLOT_BG   = "#060c14"
PAPER_BG  = "#070d14"
GRID_COL  = "#0d1e2d"
TEXT_COL  = "#6a8fa8"
CREAM     = "#c8dae8"
ACCENT    = "#00c8ff"
DANGER    = "#ff3e3e"
SAFE      = "#00e676"
YELLOW    = "#ffd740"

def plotly_layout(title="", height=340):
    return dict(
        title=dict(
            text=title,
            font=dict(family="Share Tech Mono", size=12, color=CREAM),
            x=0.02, xanchor="left"
        ),
        paper_bgcolor=PAPER_BG,
        plot_bgcolor=PLOT_BG,
        font=dict(family="Share Tech Mono", color=TEXT_COL, size=10),
        height=height,
        margin=dict(l=45, r=20, t=45, b=45),
        xaxis=dict(gridcolor=GRID_COL, linecolor=GRID_COL, tickcolor=GRID_COL),
        yaxis=dict(gridcolor=GRID_COL, linecolor=GRID_COL, tickcolor=GRID_COL),
    )

LEGEND_H = dict(
    bgcolor="rgba(0,0,0,0)", bordercolor="#0f2235", borderwidth=1,
    orientation="h", yanchor="bottom", y=-0.22, xanchor="center", x=0.5,
    font=dict(color=CREAM, size=10, family="Share Tech Mono")
)


#  Sidebar 
with st.sidebar:
    st.markdown("""
    <div class="sidebar-brand">
      <div class="brand-shield"></div>
      <div class="brand-title">KNN Detection</div>
      <div class="brand-sub">DDoS Traffic Classifier</div>
    </div>
    """, unsafe_allow_html=True)

    pages = [
        ("Dashboard",        ""),
        ("Dataset",          ""),
        ("Training Model",   ""),
        ("Detection Result", ""),
    ]
    for p, icon in pages:
        is_active = st.session_state.page == p
        if st.button(f"{icon}  {p}", key=f"nav_{p}", use_container_width=True):
            st.session_state.page = p
            st.rerun()

    st.markdown("<hr style='border-color:#0f2235; margin: 1.2rem 0 1rem 0'>", unsafe_allow_html=True)

    # Model status
    if st.session_state.trained:
        st.markdown("""
        <div style="font-size:0.65rem;letter-spacing:0.1em;text-transform:uppercase;
                    color:#3a5870;margin-bottom:0.4rem;font-family:'Share Tech Mono',monospace;">
          Model Status
        </div>
        <div style="display:flex;align-items:center;gap:8px;">
          <div style="width:8px;height:8px;border-radius:50%;background:#00e676;
                      box-shadow:0 0 8px #00e676;"></div>
          <span style="font-size:0.8rem;font-weight:600;color:#00e676;
                       font-family:'Share Tech Mono',monospace;">TRAINED</span>
        </div>
        """, unsafe_allow_html=True)
        if st.session_state.accuracy is not None:
            acc_pct = f"{st.session_state.accuracy*100:.2f}%"
            st.markdown(f"""
            <div style="margin-top:0.6rem;font-size:0.75rem;color:#6a8fa8;
                        font-family:'Share Tech Mono',monospace;">
              Accuracy: <span style="color:#00c8ff;">{acc_pct}</span><br>
              K = <span style="color:#ffd740;">{st.session_state.k_value}</span>
            </div>
            """, unsafe_allow_html=True)
    else:
        st.markdown("""
        <div style="font-size:0.65rem;letter-spacing:0.1em;text-transform:uppercase;
                    color:#3a5870;margin-bottom:0.4rem;font-family:'Share Tech Mono',monospace;">
          Model Status
        </div>
        <div style="display:flex;align-items:center;gap:8px;">
          <div style="width:8px;height:8px;border-radius:50%;background:#3a5870;"></div>
          <span style="font-size:0.8rem;color:#3a5870;
                       font-family:'Share Tech Mono',monospace;">NOT TRAINED</span>
        </div>
        """, unsafe_allow_html=True)

    if st.session_state.df is not None:
        n = len(st.session_state.df)
        st.markdown(f"""
        <div style="margin-top:1rem;font-size:0.65rem;letter-spacing:0.1em;
                    text-transform:uppercase;color:#3a5870;margin-bottom:0.3rem;
                    font-family:'Share Tech Mono',monospace;">Dataset</div>
        <div style="font-size:0.78rem;color:#6a8fa8;font-family:'Share Tech Mono',monospace;">
          {n:,} records loaded
        </div>
        """, unsafe_allow_html=True)

    st.markdown("""
    <div style="position:absolute;bottom:1.5rem;left:0.5rem;right:0.5rem;
                font-size:0.62rem;color:#1a3040;text-align:center;
                font-family:'Share Tech Mono',monospace;line-height:1.5;">
      Implementasi KNN<br>Deteksi Serangan DDoS
    </div>
    """, unsafe_allow_html=True)


page = st.session_state.page


# 
# PAGE: DASHBOARD
# 
if page == "Dashboard":

    # Hero banner
    st.markdown("""
    <div class="hero-banner">
      <div class="hero-tag"> &nbsp; Network Security Research</div>
      <div class="hero-title">Implementasi KNN dalam<br>Deteksi Serangan DDoS</div>
    </div>
    """, unsafe_allow_html=True)

    #  Quick stats row 
    col1, col2, col3, col4 = st.columns(4)

    df_loaded = st.session_state.df
    n_total   = len(df_loaded) if df_loaded is not None else 0
    n_normal  = int((df_loaded["Label"] == 0).sum()) if (df_loaded is not None and "Label" in df_loaded.columns) else 0
    n_ddos    = int((df_loaded["Label"] == 1).sum()) if (df_loaded is not None and "Label" in df_loaded.columns) else 0
    acc_str   = f"{st.session_state.accuracy*100:.2f}%" if st.session_state.accuracy is not None else "—"

    with col1:
        st.markdown(f"""
        <div class="metric-card">
          <div class="metric-label">Total Records</div>
          <div class="metric-value" style="color:#c8dae8;">{n_total:,}</div>
          <div class="metric-sub">{'dataset loaded' if n_total > 0 else 'no dataset'}</div>
        </div>""", unsafe_allow_html=True)
    with col2:
        st.markdown(f"""
        <div class="metric-card">
          <div class="metric-label">Normal Traffic</div>
          <div class="metric-value" style="color:{SAFE};">{n_normal:,}</div>
          <div class="metric-sub">label = 0</div>
        </div>""", unsafe_allow_html=True)
    with col3:
        st.markdown(f"""
        <div class="metric-card">
          <div class="metric-label">DDoS Traffic</div>
          <div class="metric-value" style="color:{DANGER};">{n_ddos:,}</div>
          <div class="metric-sub">label = 1</div>
        </div>""", unsafe_allow_html=True)
    with col4:
        st.markdown(f"""
        <div class="metric-card">
          <div class="metric-label">Model Accuracy</div>
          <div class="metric-value" style="color:{ACCENT};">{acc_str}</div>
          <div class="metric-sub">{'KNN k=' + str(st.session_state.k_value) if st.session_state.trained else 'not trained yet'}</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("<hr class='divider'>", unsafe_allow_html=True)

    #  Two-column: Charts + Guide 
    left_col, right_col = st.columns([3, 2], gap="large")

    with left_col:
        if df_loaded is not None and "Label" in df_loaded.columns:
            counts      = df_loaded["Label"].value_counts().sort_index()
            pie_labels  = [("Normal" if i == 0 else "DDoS") for i in counts.index]
            pie_vals    = counts.values.tolist()
            pie_pct     = [v / sum(pie_vals) * 100 for v in pie_vals]

            fig_pie = go.Figure(go.Pie(
                labels=pie_labels,
                values=pie_vals,
                hole=0.62,
                marker=dict(
                    colors=[SAFE, DANGER],
                    line=dict(color=PLOT_BG, width=3)
                ),
                textfont=dict(family="Share Tech Mono", size=11, color=CREAM),
                hovertemplate="<b>%{label}</b><br>%{value:,} records<br>%{percent}<extra></extra>",
            ))
            fig_pie.update_layout(
                **plotly_layout("DISTRIBUSI KELAS DATASET", height=300),
                showlegend=True,
                legend=LEGEND_H,
                annotations=[dict(
                    text=f"<span style='font-size:16px;font-weight:700;'>{n_total:,}</span><br><span style='font-size:10px;'>records</span>",
                    x=0.5, y=0.5, showarrow=False,
                    font=dict(size=14, color=CREAM, family="Share Tech Mono"),
                    align="center"
                )]
            )
            st.plotly_chart(fig_pie, use_container_width=True, config={"displayModeBar": False})

            # Mini bar chart for feature count teaser
            if st.session_state.trained:
                # Show performance radar-style bar
                metrics_data = {
                    "Accuracy":  st.session_state.accuracy or 0,
                    "Precision": st.session_state.precision or 0,
                    "Recall":    st.session_state.recall or 0,
                    "F1-Score":  st.session_state.f1 or 0,
                }
                fig_metrics = go.Figure()
                colors_m = [ACCENT, SAFE, YELLOW, "#a78bfa"]
                for i, (k, v) in enumerate(metrics_data.items()):
                    fig_metrics.add_trace(go.Bar(
                        name=k, x=[k], y=[v * 100],
                        marker_color=colors_m[i],
                        marker_line=dict(color=PLOT_BG, width=1),
                        text=[f"{v*100:.1f}%"],
                        textposition="outside",
                        textfont=dict(color=CREAM, family="Share Tech Mono", size=11),
                        hovertemplate=f"<b>{k}</b>: %{{y:.2f}}%<extra></extra>",
                        width=0.5,
                    ))
                lm = plotly_layout("PERFORMA MODEL KNN", height=260)
                lm["yaxis"] = dict(range=[0, 115], gridcolor=GRID_COL, linecolor=GRID_COL,
                                   tickformat=".0f", ticksuffix="%", color=TEXT_COL)
                lm["xaxis"] = dict(color=CREAM, tickfont=dict(size=11, family="Share Tech Mono", color=CREAM))
                fig_metrics.update_layout(**lm, showlegend=False, barmode="group")
                st.plotly_chart(fig_metrics, use_container_width=True, config={"displayModeBar": False})

        else:
            st.markdown("""
            <div style="background:var(--bg3);border:1px dashed var(--border2);border-radius:10px;
                        padding:3.5rem 2rem;text-align:center;margin-top:0.5rem;">
              <div style="font-size:1.8rem;margin-bottom:0.8rem;"></div>
              <div style="font-size:0.9rem;font-weight:600;color:#3a5870;margin-bottom:0.4rem;">
                Belum Ada Dataset
              </div>
              <div style="font-size:0.78rem;color:#254060;font-family:'Share Tech Mono',monospace;">
                Pergi ke halaman Dataset → Upload file CSV
              </div>
            </div>
            """, unsafe_allow_html=True)

    with right_col:
        # About KNN section
        st.markdown("""
        <div class="info-box" style="margin-bottom:1rem;">
          <div style="font-size:0.65rem;letter-spacing:0.12em;text-transform:uppercase;
                      color:var(--text3);font-family:'Share Tech Mono',monospace;margin-bottom:0.8rem;">
            Tentang Algoritma
          </div>
          <div style="font-size:0.88rem;font-weight:600;color:#ddeeff;margin-bottom:0.4rem;">
            K-Nearest Neighbors (KNN)
          </div>
          <div style="font-size:0.78rem;color:var(--text2);line-height:1.6;">
            KNN adalah algoritma supervised learning yang mengklasifikasikan data baru
            berdasarkan <strong>K tetangga terdekat</strong> dalam ruang fitur.
            Jarak dihitung menggunakan metrik Euclidean, Manhattan, atau Minkowski.
          </div>
        </div>
        """, unsafe_allow_html=True)

        # Workflow steps
        st.markdown("""
        <div class="info-box">
          <div style="font-size:0.65rem;letter-spacing:0.12em;text-transform:uppercase;
                      color:var(--text3);font-family:'Share Tech Mono',monospace;margin-bottom:0.8rem;">
            Alur Penggunaan
          </div>
          <div class="step-row">
            <div class="step-num">1</div>
            <div>
              <div class="step-title">Upload Dataset</div>
              <div class="step-desc">Buka halaman <em>Dataset</em> dan upload file CSV yang telah dipreproses.</div>
            </div>
          </div>
          <div class="step-row">
            <div class="step-num">2</div>
            <div>
              <div class="step-title">Konfigurasi KNN</div>
              <div class="step-desc">Atur nilai K, ukuran test set, dan metrik jarak di halaman <em>Training Model</em>.</div>
            </div>
          </div>
          <div class="step-row">
            <div class="step-num">3</div>
            <div>
              <div class="step-title">Training Model</div>
              <div class="step-desc">Jalankan pelatihan KNN dengan klik tombol <em>Run KNN Training</em>.</div>
            </div>
          </div>
          <div class="step-row">
            <div class="step-num">4</div>
            <div>
              <div class="step-title">Lihat Hasil Deteksi</div>
              <div class="step-desc">Analisis akurasi, confusion matrix, dan tabel prediksi di halaman <em>Detection Result</em>.</div>
            </div>
          </div>
        </div>
        """, unsafe_allow_html=True)

    #  Performance row if trained 
    if st.session_state.trained:
        st.markdown("<hr class='divider'>", unsafe_allow_html=True)
        st.markdown("""
        <div style="font-size:0.68rem;letter-spacing:0.12em;text-transform:uppercase;
                    color:var(--text3);font-family:'Share Tech Mono',monospace;margin-bottom:1rem;">
          Ringkasan Hasil Training
        </div>""", unsafe_allow_html=True)

        pm1, pm2, pm3, pm4 = st.columns(4)
        perf_items = [
            ("Accuracy",  st.session_state.accuracy,  ACCENT,  "overall correctness"),
            ("Precision", st.session_state.precision, SAFE,    "ddos precision"),
            ("Recall",    st.session_state.recall,    YELLOW,  "ddos recall"),
            ("F1-Score",  st.session_state.f1,        "#a78bfa","harmonic mean"),
        ]
        for col, (label, val, color, sub) in zip([pm1, pm2, pm3, pm4], perf_items):
            with col:
                display = f"{val*100:.2f}%" if val is not None else "—"
                col.markdown(f"""
                <div class="metric-card">
                  <div class="metric-label">{label}</div>
                  <div class="metric-value" style="color:{color};font-size:1.7rem;">{display}</div>
                  <div class="metric-sub">{sub}</div>
                </div>""", unsafe_allow_html=True)


# 
# PAGE: DATASET
# 
elif page == "Dataset":
    st.markdown("""
    <div class="page-header">
      <div class="page-title">Dataset</div>
      <div class="page-subtitle">// upload &amp; inspect network traffic data</div>
    </div>
    """, unsafe_allow_html=True)

    uploaded = st.file_uploader(
        "Upload CSV atau XLSX",
        type=["csv", "xlsx"],
        label_visibility="visible",
        key="dataset_uploader",
        help="Dataset CICIDS2017 atau format serupa dengan kolom 'Label' (0=Normal, 1=DDoS)"
    )

    if uploaded is not None:
        # Only reload if it's a new file (different name or not yet loaded)
        prev_name = st.session_state.get("dataset_filename", None)
        if prev_name != uploaded.name:
            try:
                with st.spinner("Memuat dataset..."):
                    if uploaded.name.endswith(".csv"):
                        df = pd.read_csv(uploaded)
                    else:
                        df = pd.read_excel(uploaded)

                    df.columns = df.columns.str.strip()
                    df = df.replace([np.inf, -np.inf], np.nan).dropna()
                    st.session_state.df = df
                    st.session_state.dataset_filename = uploaded.name
                    st.session_state.trained = False
                    st.session_state.accuracy = None
                st.success(f"Dataset berhasil dimuat — **{len(df):,} records**, **{len(df.columns)} kolom**")
                col_btn1, col_btn2, _ = st.columns([1, 1, 2])
                with col_btn1:
                    if st.button("Lihat di Dashboard", key="go_dashboard"):
                        st.session_state.page = "Dashboard"
                        st.rerun()
                with col_btn2:
                    if st.button("Lanjut ke Training", key="go_training"):
                        st.session_state.page = "Training Model"
                        st.rerun()
            except Exception as e:
                st.error(f"Gagal memuat file: {e}")
        else:
            n_rec = len(st.session_state.df) if st.session_state.df is not None else 0
            st.success(f"Dataset aktif: **{uploaded.name}** — **{n_rec:,} records**")
            col_btn1, col_btn2, _ = st.columns([1, 1, 2])
            with col_btn1:
                if st.button("Lihat di Dashboard", key="go_dashboard2"):
                    st.session_state.page = "Dashboard"
                    st.rerun()
            with col_btn2:
                if st.button("Lanjut ke Training", key="go_training2"):
                    st.session_state.page = "Training Model"
                    st.rerun()

    if st.session_state.df is not None:
        df = st.session_state.df
        st.markdown("<hr class='divider'>", unsafe_allow_html=True)

        # Summary stats
        c1, c2, c3, c4 = st.columns(4)
        n_normal_d = int((df["Label"] == 0).sum()) if "Label" in df.columns else 0
        n_ddos_d   = int((df["Label"] == 1).sum()) if "Label" in df.columns else 0
        stats_info = [
            ("Rows",        f"{len(df):,}",       "#c8dae8"),
            ("Columns",     str(len(df.columns)), "#c8dae8"),
            ("Normal",      f"{n_normal_d:,}",    SAFE),
            ("DDoS Attack", f"{n_ddos_d:,}",      DANGER),
        ]
        for col, (label, val, color) in zip([c1, c2, c3, c4], stats_info):
            with col:
                col.markdown(f"""
                <div class="metric-card">
                  <div class="metric-label">{label}</div>
                  <div class="metric-value" style="color:{color};font-size:1.6rem;">{val}</div>
                </div>""", unsafe_allow_html=True)

        st.markdown("<hr class='divider'>", unsafe_allow_html=True)

        # Data Preview
        st.markdown("""
        <div style="font-size:0.68rem;letter-spacing:0.12em;text-transform:uppercase;
                    color:var(--text3);font-family:'Share Tech Mono',monospace;margin-bottom:0.8rem;">
          Data Preview (100 baris pertama)
        </div>""", unsafe_allow_html=True)

        try:
            preview_df = df.head(100).copy()
            if "Label" in preview_df.columns:
                preview_df["Label"] = preview_df["Label"].map({0: "Normal", 1: "DDoS"}).fillna(preview_df["Label"])
            # Reset index for clean display
            preview_df = preview_df.reset_index(drop=True)
            st.dataframe(
                preview_df,
                use_container_width=True,
                height=350,
                hide_index=False,
            )
        except Exception as e:
            st.error(f"Gagal menampilkan preview: {e}")
            # Fallback: show as plain table
            try:
                st.write(df.head(20))
            except:
                pass

        st.markdown("<hr class='divider'>", unsafe_allow_html=True)

        # Statistical Summary
        st.markdown("""
        <div style="font-size:0.68rem;letter-spacing:0.12em;text-transform:uppercase;
                    color:var(--text3);font-family:'Share Tech Mono',monospace;margin-bottom:0.8rem;">
          Statistical Summary
        </div>""", unsafe_allow_html=True)

        try:
            num_cols_stat = df.select_dtypes(include=[np.number]).columns.tolist()
            if "Label" in num_cols_stat:
                num_cols_stat.remove("Label")
            if len(num_cols_stat) == 0:
                st.warning("Tidak ada kolom numerik yang ditemukan.")
            else:
                desc_df = df[num_cols_stat[:20]].describe().round(4)
                st.dataframe(
                    desc_df,
                    use_container_width=True,
                    height=310,
                )
        except Exception as e:
            st.error(f"Gagal menampilkan statistical summary: {e}")
            try:
                st.write(df.describe().round(4))
            except:
                pass

        # Label Distribution Chart
        if "Label" in df.columns:
            st.markdown("<hr class='divider'>", unsafe_allow_html=True)
            st.markdown("""
            <div style="font-size:0.68rem;letter-spacing:0.12em;text-transform:uppercase;
                        color:var(--text3);font-family:'Share Tech Mono',monospace;margin-bottom:0.8rem;">
              Distribusi Label
            </div>""", unsafe_allow_html=True)

            try:
                col_chart1, col_chart2 = st.columns(2)
                counts_d = df["Label"].value_counts().sort_index()
                lbl_map  = {0: "Normal", 1: "DDoS"}
                pie_l    = [lbl_map.get(i, str(i)) for i in counts_d.index]
                pie_v    = counts_d.values.tolist()

                with col_chart1:
                    fig_d1 = go.Figure(go.Pie(
                        labels=pie_l, values=pie_v, hole=0.6,
                        marker=dict(colors=[SAFE, DANGER], line=dict(color=PLOT_BG, width=2)),
                        textfont=dict(family="Share Tech Mono", size=11, color=CREAM),
                        hovertemplate="<b>%{label}</b><br>%{value:,}<br>%{percent}<extra></extra>",
                    ))
                    fig_d1.update_layout(
                        **plotly_layout("DISTRIBUSI KELAS", height=280),
                        showlegend=True, legend=LEGEND_H
                    )
                    st.plotly_chart(fig_d1, use_container_width=True, config={"displayModeBar": False})

                with col_chart2:
                    fig_d2 = go.Figure(go.Bar(
                        x=pie_l, y=pie_v,
                        marker=dict(color=[SAFE, DANGER], line=dict(color=PLOT_BG, width=1)),
                        text=[f"{v:,}" for v in pie_v],
                        textposition="outside",
                        textfont=dict(color=CREAM, family="Share Tech Mono", size=11),
                        hovertemplate="<b>%{x}</b><br>%{y:,} records<extra></extra>",
                        width=0.5,
                    ))
                    ld2 = plotly_layout("JUMLAH RECORD PER KELAS", height=280)
                    ld2["yaxis"] = dict(gridcolor=GRID_COL, linecolor=GRID_COL, tickformat=",", color=TEXT_COL)
                    ld2["xaxis"] = dict(color=CREAM, tickfont=dict(size=13, family="Share Tech Mono", color=CREAM))
                    fig_d2.update_layout(**ld2, bargap=0.45)
                    st.plotly_chart(fig_d2, use_container_width=True, config={"displayModeBar": False})
            except Exception as e:
                st.error(f"Gagal menampilkan chart distribusi: {e}")

    else:
        st.markdown("""
        <div style="background:var(--bg3);border:1px dashed var(--border2);border-radius:12px;
                    padding:4rem 2rem;text-align:center;margin-top:1rem;">
          <div style="font-size:2.5rem;margin-bottom:1rem;"></div>
          <div style="font-size:1rem;font-weight:600;color:#2a4060;margin-bottom:0.5rem;">
            Belum Ada Dataset
          </div>
          <div style="font-size:0.8rem;color:#1a3050;font-family:'Share Tech Mono',monospace;">
            Upload file CSV di atas untuk mulai
          </div>
        </div>
        """, unsafe_allow_html=True)


# 
# PAGE: TRAINING MODEL
# 
elif page == "Training Model":
    st.markdown("""
    <div class="page-header">
      <div class="page-title">Training Model</div>
      <div class="page-subtitle">// configure &amp; train K-Nearest Neighbors classifier</div>
    </div>
    """, unsafe_allow_html=True)

    if st.session_state.df is None:
        st.markdown("""
        <div style="background:var(--bg3);border:1px solid var(--border2);border-radius:10px;
                    padding:2rem;text-align:center;">
          <div style="color:var(--text2);font-size:0.9rem;">
            Belum ada dataset. Silakan upload dataset di halaman <strong>Dataset</strong> terlebih dahulu.
          </div>
        </div>
        """, unsafe_allow_html=True)
    else:
        df = st.session_state.df
        num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        if "Label" in num_cols:
            num_cols.remove("Label")

        col_cfg, col_run = st.columns([1, 1], gap="large")

        with col_cfg:
            st.markdown("""
            <div style="font-size:0.65rem;letter-spacing:0.12em;text-transform:uppercase;
                        color:var(--text3);font-family:'Share Tech Mono',monospace;margin-bottom:1rem;">
              Konfigurasi
            </div>""", unsafe_allow_html=True)

            k_val = st.slider(
                "Jumlah Tetangga (K)",
                min_value=1, max_value=21, step=2,
                value=st.session_state.k_value,
                help="Nilai K yang ganjil mengurangi ambiguitas tie-breaking."
            )
            st.session_state.k_value = k_val

            test_size = st.slider(
                "Ukuran Test Set",
                min_value=0.1, max_value=0.4, step=0.05,
                value=st.session_state.test_size,
                format="%.0f%%",
                help="Proporsi data untuk evaluasi."
            )
            st.session_state.test_size = test_size

            metric_opt = st.selectbox(
                "Metrik Jarak",
                ["euclidean", "manhattan", "minkowski"],
                index=0,
            )
            weight_opt = st.selectbox(
                "Fungsi Bobot",
                ["uniform", "distance"],
                index=0,
            )

            st.markdown(f"""
            <div style="margin-top:1rem;font-size:0.72rem;color:var(--text3);
                        font-family:'Share Tech Mono',monospace;">
              {len(num_cols)} fitur numerik tersedia — semua digunakan untuk training.
            </div>""", unsafe_allow_html=True)

        with col_run:
            st.markdown("""
            <div style="font-size:0.65rem;letter-spacing:0.12em;text-transform:uppercase;
                        color:var(--text3);font-family:'Share Tech Mono',monospace;margin-bottom:1rem;">
              Ringkasan Konfigurasi
            </div>""", unsafe_allow_html=True)

            st.markdown(f"""
            <div class="summary-grid" style="margin-bottom:1.5rem;">
              <div class="summary-item">
                <div class="summary-key">Algoritma</div>
                <div class="summary-val">K-Nearest Neighbors</div>
              </div>
              <div class="summary-item">
                <div class="summary-key">K Value</div>
                <div class="summary-val" style="color:{ACCENT};">{k_val}</div>
              </div>
              <div class="summary-item">
                <div class="summary-key">Train / Test</div>
                <div class="summary-val">{int((1-test_size)*100)}% / {int(test_size*100)}%</div>
              </div>
              <div class="summary-item">
                <div class="summary-key">Metrik Jarak</div>
                <div class="summary-val">{metric_opt}</div>
              </div>
              <div class="summary-item">
                <div class="summary-key">Fitur</div>
                <div class="summary-val">{len(num_cols)}</div>
              </div>
              <div class="summary-item">
                <div class="summary-key">Bobot</div>
                <div class="summary-val">{weight_opt}</div>
              </div>
            </div>
            """, unsafe_allow_html=True)

            run_btn = st.button("  Jalankan KNN Training", use_container_width=True)

            if run_btn:
                if "Label" not in df.columns:
                    st.error("Kolom 'Label' tidak ditemukan dalam dataset.")
                else:
                    with st.spinner("Training KNN sedang berjalan..."):
                        X = df[num_cols].values
                        y = df["Label"].values

                        scaler = StandardScaler()
                        X_scaled = scaler.fit_transform(X)

                        X_train, X_test, y_train, y_test = train_test_split(
                            X_scaled, y,
                            test_size=test_size,
                            random_state=42,
                            stratify=y,
                        )

                        knn = KNeighborsClassifier(
                            n_neighbors=k_val,
                            metric=metric_opt,
                            weights=weight_opt,
                            n_jobs=-1,
                        )
                        knn.fit(X_train, y_train)
                        y_pred = knn.predict(X_test)

                        acc  = accuracy_score(y_test, y_pred)
                        prec = precision_score(y_test, y_pred, zero_division=0)
                        rec  = recall_score(y_test, y_pred, zero_division=0)
                        f1   = f1_score(y_test, y_pred, zero_division=0)
                        cm   = confusion_matrix(y_test, y_pred)

                        df_result_out = pd.DataFrame({
                            "Index":     np.arange(len(y_pred)),
                            "Actual":    ["Normal" if v == 0 else "DDoS" for v in y_test],
                            "Predicted": ["Normal" if v == 0 else "DDoS" for v in y_pred],
                            "Correct":   y_test == y_pred,
                        })

                        st.session_state.model       = knn
                        st.session_state.scaler      = scaler
                        st.session_state.X_test      = X_test
                        st.session_state.y_test      = y_test
                        st.session_state.y_pred      = y_pred
                        st.session_state.accuracy    = acc
                        st.session_state.precision   = prec
                        st.session_state.recall      = rec
                        st.session_state.f1          = f1
                        st.session_state.cm          = cm
                        st.session_state.df_result   = df_result_out
                        st.session_state.trained     = True
                        st.session_state.feature_cols = num_cols
                        st.session_state.metric_opt  = metric_opt
                        st.session_state.weight_opt  = weight_opt

                    st.success("Training selesai. Lihat hasil di halaman **Detection Result**.")

        # Results after training
        if st.session_state.trained:
            st.markdown("<hr class='divider'>", unsafe_allow_html=True)
            st.markdown("""
            <div style="font-size:0.65rem;letter-spacing:0.12em;text-transform:uppercase;
                        color:var(--text3);font-family:'Share Tech Mono',monospace;margin-bottom:1rem;">
              Hasil Training
            </div>""", unsafe_allow_html=True)

            r1, r2, r3, r4 = st.columns(4)
            for col, (label, val, color) in zip(
                [r1, r2, r3, r4],
                [
                    ("Accuracy",  st.session_state.accuracy,  ACCENT),
                    ("Precision", st.session_state.precision, SAFE),
                    ("Recall",    st.session_state.recall,    YELLOW),
                    ("F1-Score",  st.session_state.f1,        "#a78bfa"),
                ]
            ):
                with col:
                    col.markdown(f"""
                    <div class="metric-card">
                      <div class="metric-label">{label}</div>
                      <div class="metric-value" style="color:{color};font-size:1.7rem;">{val*100:.2f}%</div>
                    </div>""", unsafe_allow_html=True)


# 
# PAGE: DETECTION RESULT
# 
elif page == "Detection Result":
    st.markdown("""
    <div class="page-header">
      <div class="page-title">Detection Result</div>
      <div class="page-subtitle">// visualizations, metrics, and prediction table</div>
    </div>
    """, unsafe_allow_html=True)

    if not st.session_state.trained:
        st.markdown("""
        <div style="background:var(--bg3);border:1px solid var(--border2);border-radius:10px;
                    padding:2.5rem;text-align:center;">
          <div style="font-size:0.9rem;color:var(--text2);">
            Model belum dilatih. Buka halaman <strong>Training Model</strong> untuk menjalankan KNN.
          </div>
        </div>
        """, unsafe_allow_html=True)
    else:
        y_pred    = st.session_state.y_pred
        y_test    = st.session_state.y_test
        cm        = st.session_state.cm
        acc       = st.session_state.accuracy
        prec      = st.session_state.precision
        rec       = st.session_state.recall
        f1        = st.session_state.f1
        df_result = st.session_state.df_result

        n_ddos_det = int((y_pred == 1).sum())
        pct_ddos   = n_ddos_det / len(y_pred) * 100

        #  Status banner 
        if n_ddos_det > 0:
            st.markdown(f"""
            <div class="alert-attack">
              <div class="alert-title">Status Deteksi Keseluruhan</div>
              <div class="alert-body" style="color:{DANGER};">
                SERANGAN DDoS TERDETEKSI — {n_ddos_det:,} aliran berbahaya ({pct_ddos:.1f}% dari test set)
              </div>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown("""
            <div class="alert-normal">
              <div class="alert-title">Status Deteksi Keseluruhan</div>
              <div class="alert-body" style="color:#00e676;">
                TRAFIK NORMAL — Tidak ada serangan DDoS terdeteksi
              </div>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("<hr class='divider'>", unsafe_allow_html=True)

        #  Metrics row 
        st.markdown("""
        <div style="font-size:0.65rem;letter-spacing:0.12em;text-transform:uppercase;
                    color:var(--text3);font-family:'Share Tech Mono',monospace;margin-bottom:1rem;">
          Metrik Performa
        </div>""", unsafe_allow_html=True)

        m1, m2, m3, m4, m5 = st.columns(5)
        for col, (label, val, color, sub) in zip(
            [m1, m2, m3, m4, m5],
            [
                ("Accuracy",     f"{acc*100:.2f}%",          ACCENT,    "overall"),
                ("Precision",    f"{prec*100:.2f}%",         SAFE,      "ddos"),
                ("Recall",       f"{rec*100:.2f}%",          YELLOW,    "ddos"),
                ("F1-Score",     f"{f1*100:.2f}%",           "#a78bfa", "harmonic"),
                ("Test Samples", f"{len(y_test):,}",         "#c8dae8", f"K = {st.session_state.k_value}"),
            ]
        ):
            with col:
                col.markdown(f"""
                <div class="metric-card">
                  <div class="metric-label">{label}</div>
                  <div class="metric-value" style="color:{color};font-size:1.5rem;">{val}</div>
                  <div class="metric-sub">{sub}</div>
                </div>""", unsafe_allow_html=True)

        st.markdown("<hr class='divider'>", unsafe_allow_html=True)

        #  Charts row 
        st.markdown("""
        <div style="font-size:0.65rem;letter-spacing:0.12em;text-transform:uppercase;
                    color:var(--text3);font-family:'Share Tech Mono',monospace;margin-bottom:1rem;">
          Visualisasi
        </div>""", unsafe_allow_html=True)

        ch1, ch2, ch3 = st.columns([1, 1, 1])

        # Pie: Predicted distribution
        with ch1:
            pred_counts = pd.Series(y_pred).map({0: "Normal", 1: "DDoS"}).value_counts()
            fig1 = go.Figure(go.Pie(
                labels=pred_counts.index.tolist(),
                values=pred_counts.values.tolist(),
                hole=0.58,
                marker=dict(colors=[SAFE, DANGER], line=dict(color=PLOT_BG, width=2)),
                textfont=dict(family="Share Tech Mono", size=10, color=CREAM),
                hovertemplate="<b>%{label}</b><br>%{value:,}<br>%{percent}<extra></extra>",
            ))
            layout1 = plotly_layout("DISTRIBUSI PREDIKSI", height=300)
            fig1.update_layout(
                **layout1,
                showlegend=True,
                legend=LEGEND_H,
            )
            st.plotly_chart(fig1, use_container_width=True, config={"displayModeBar": False})

        # Bar: Actual vs Predicted — FIX: don't override yaxis from plotly_layout
        with ch2:
            cats    = ["Normal", "DDoS"]
            actual_c = [int((y_test == 0).sum()), int((y_test == 1).sum())]
            pred_c   = [int((y_pred == 0).sum()), int((y_pred == 1).sum())]

            fig2 = go.Figure()
            fig2.add_trace(go.Bar(
                name="Actual", x=cats, y=actual_c,
                marker_color=[SAFE, DANGER],
                marker_line=dict(color=PLOT_BG, width=1),
                opacity=0.65,
                hovertemplate="%{x} Actual: %{y:,}<extra></extra>",
            ))
            fig2.add_trace(go.Bar(
                name="Predicted", x=cats, y=pred_c,
                marker_color=["#007a40", "#8a1010"],
                marker_line=dict(color=[SAFE, DANGER], width=1),
                opacity=0.9,
                hovertemplate="%{x} Predicted: %{y:,}<extra></extra>",
            ))

            layout2 = plotly_layout("ACTUAL VS PREDICTED", height=300)
            # Safely override yaxis and xaxis WITHIN the layout dict — no conflict
            layout2["yaxis"] = dict(
                showgrid=True, gridcolor=GRID_COL, linecolor=GRID_COL,
                tickformat=",", color=TEXT_COL
            )
            layout2["xaxis"] = dict(
                color=CREAM, linecolor=GRID_COL,
                tickfont=dict(size=12, family="Share Tech Mono", color=CREAM)
            )
            fig2.update_layout(
                **layout2,
                barmode="group",
                bargap=0.25,
                bargroupgap=0.05,
                legend=LEGEND_H,
            )
            st.plotly_chart(fig2, use_container_width=True, config={"displayModeBar": False})

        # Heatmap: Confusion Matrix — same fix
        with ch3:
            z     = cm[::-1]
            x_lbl = ["Pred Normal", "Pred DDoS"]
            y_lbl = ["Act DDoS", "Act Normal"]
            text_z = [[f"{v:,}" for v in row] for row in z]

            fig3 = go.Figure(go.Heatmap(
                z=z, x=x_lbl, y=y_lbl,
                text=text_z, texttemplate="%{text}",
                textfont=dict(family="Share Tech Mono", size=14, color=CREAM),
                colorscale=[
                    [0.0, "#060c14"],
                    [0.3, "#0b2040"],
                    [0.6, "#0060a0"],
                    [1.0, ACCENT],
                ],
                showscale=False,
                hovertemplate="%{y}<br>%{x}<br>Count: %{z}<extra></extra>",
            ))

            layout3 = plotly_layout("CONFUSION MATRIX", height=300)
            layout3["xaxis"] = dict(
                side="bottom", color=CREAM,
                tickfont=dict(size=10, family="Share Tech Mono", color=CREAM)
            )
            layout3["yaxis"] = dict(
                color=CREAM,
                tickfont=dict(size=10, family="Share Tech Mono", color=CREAM)
            )
            fig3.update_layout(**layout3)
            st.plotly_chart(fig3, use_container_width=True, config={"displayModeBar": False})

        st.markdown("<hr class='divider'>", unsafe_allow_html=True)

        #  Classification report text 
        with st.expander("Classification Report (Detail)", expanded=False):
            report = classification_report(
                y_test, y_pred,
                target_names=["Normal", "DDoS"],
                zero_division=0
            )
            st.code(report, language="")

        st.markdown("<hr class='divider'>", unsafe_allow_html=True)

        #  Prediction table 
        st.markdown("""
        <div style="font-size:0.65rem;letter-spacing:0.12em;text-transform:uppercase;
                    color:var(--text3);font-family:'Share Tech Mono',monospace;margin-bottom:1rem;">
          Tabel Prediksi
        </div>""", unsafe_allow_html=True)

        col_filter, col_info = st.columns([1, 2])
        with col_filter:
            filter_opt = st.selectbox(
                "Filter prediksi",
                ["Semua", "Normal", "DDoS", "Salah saja"],
                label_visibility="collapsed",
            )

        tbl = df_result.copy()
        if filter_opt == "Normal":
            tbl = tbl[tbl["Predicted"] == "Normal"]
        elif filter_opt == "DDoS":
            tbl = tbl[tbl["Predicted"] == "DDoS"]
        elif filter_opt == "Salah saja":
            tbl = tbl[~tbl["Correct"]]

        tbl["Correct"] = tbl["Correct"].map({True: "Benar", False: "Salah"})
        tbl = tbl.drop(columns=["Index"])

        with col_info:
            st.markdown(
                f"<div style='font-size:0.78rem;color:var(--text2);padding-top:0.5rem;"
                f"font-family:\"Share Tech Mono\",monospace;'>Menampilkan {len(tbl):,} dari {len(df_result):,} record</div>",
                unsafe_allow_html=True
            )

        st.dataframe(tbl, use_container_width=True, height=380)