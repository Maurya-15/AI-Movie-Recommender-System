"""
pages/5_Model_Performance.py
Premium Model Performance and Experimentation Dashboard.
Strictly Read-Only access to artifacts.
"""

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import json
import os
import io

from utils.ui_components import inject_css, render_sidebar_nav, render_page_header
EXPERIMENT_LOG_PATH = "artifacts/experiment_logs.json"
ABLATION_LOG_PATH = "artifacts/ablation_results.json"

st.set_page_config(page_title="Model Performance", page_icon="📈", layout="wide", initial_sidebar_state="expanded")
inject_css()

with st.sidebar:
    render_sidebar_nav()

# ── DATA FETCHING ──────────────────────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def load_experiments():
    if os.path.exists(EXPERIMENT_LOG_PATH):
        with open(EXPERIMENT_LOG_PATH, 'r') as f:
            return pd.DataFrame(json.load(f))
    return pd.DataFrame()

@st.cache_data(show_spinner=False)
def load_ablation():
    if os.path.exists(ABLATION_LOG_PATH):
        with open(ABLATION_LOG_PATH, 'r') as f:
            return pd.DataFrame(json.load(f))
    return pd.DataFrame()

df_exp = load_experiments()
df_abl = load_ablation()

# ── EMPTY STATE ────────────────────────────────────────────────────────────────
if df_exp.empty:
    render_page_header("📈 AI Research Dashboard", "Review machine learning experimentation and performance.")
    st.warning("⚠️ No experiment logs found. Please run the training pipeline first.")
    st.stop()

# Derive best model (Lowest Test_RMSE)
df_exp = df_exp.sort_values("Test_RMSE", ascending=True).reset_index(drop=True)
best_model_row = df_exp.iloc[0]
best_model_name = best_model_row['Model']
best_r2 = df_exp['Test_R2'].max()
lowest_rmse = df_exp['Test_RMSE'].min()
lowest_mae = df_exp['Test_MAE'].min()
best_cv = df_exp['CV_Mean_RMSE'].min()

# ── TOP KPI SECTION ────────────────────────────────────────────────────────────
render_page_header("📈 AI Research Dashboard", "Comprehensive review of the Phase 2 Machine Learning experimentation.")

st.markdown("### 🏆 Top Experiment Metrics")

c1, c2, c3, c4 = st.columns(4)
c1.markdown(f'<div class="metric-card"><div class="metric-value">{best_model_name}</div><div class="metric-label">Best Algorithm</div></div>', unsafe_allow_html=True)
c2.markdown(f'<div class="metric-card"><div class="metric-value">{lowest_rmse:.4f}</div><div class="metric-label">Lowest RMSE</div></div>', unsafe_allow_html=True)
c3.markdown(f'<div class="metric-card"><div class="metric-value">{best_r2:.4f}</div><div class="metric-label">Highest R² Score</div></div>', unsafe_allow_html=True)
c4.markdown(f'<div class="metric-card"><div class="metric-value">{best_cv:.4f}</div><div class="metric-label">Best CV Score (RMSE)</div></div>', unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)
c5, c6, c7, c8 = st.columns(4)
c5.markdown(f'<div class="metric-card"><div class="metric-value">{lowest_mae:.4f}</div><div class="metric-label">Lowest MAE</div></div>', unsafe_allow_html=True)
c6.markdown(f'<div class="metric-card"><div class="metric-value">{len(df_exp["Model"].unique())}</div><div class="metric-label">Models Evaluated</div></div>', unsafe_allow_html=True)
c7.markdown(f'<div class="metric-card"><div class="metric-value">{len(df_exp)}</div><div class="metric-label">Total Experiments</div></div>', unsafe_allow_html=True)

latest_time = pd.to_datetime(df_exp['Timestamp'].max()).strftime("%Y-%m-%d %H:%M") if 'Timestamp' in df_exp else "Not Available"
c8.markdown(f'<div class="metric-card"><div class="metric-value">{latest_time}</div><div class="metric-label">Last Training Run</div></div>', unsafe_allow_html=True)

# ── BEST MODEL PANEL ───────────────────────────────────────────────────────────
st.markdown("<div class='section-divider'></div>", unsafe_allow_html=True)
st.markdown("### 🥇 Winning Model Analysis")

train_t = best_model_row.get('Train_Time_s', 'N/A')
pred_t = best_model_row.get('Prediction_Time_s', 'N/A')

st.markdown(f"""
<div style="background:linear-gradient(135deg, rgba(229,9,20,0.1) 0%, var(--bg-card) 100%); border:1px solid var(--accent-red); border-radius:var(--radius-lg); padding:2rem;">
    <h2 style="margin-top:0; color:var(--accent-red); font-weight:900;">{best_model_name}</h2>
    <p style="color:var(--text-secondary); font-size:1.1rem; max-width:800px; margin-bottom:1.5rem;">
        <strong>Why it won:</strong> {best_model_name} achieved the lowest Test RMSE ({lowest_rmse:.4f}) and the highest generalisation capability across the evaluation set, making it the mathematically superior choice for production.
    </p>
    <div style="display:flex; gap:2rem; flex-wrap:wrap;">
        <div style="flex:1; min-width:200px;">
            <strong style="color:var(--text-muted); text-transform:uppercase; font-size:0.8rem;">Performance Advantages</strong>
            <ul style="margin-top:0.5rem; color:var(--text-secondary); font-size:0.9rem;">
                <li>Superior Error Minimisation (RMSE: {lowest_rmse:.4f})</li>
                <li>Reliable Cross-Validation Stability (CV Std Dev: {best_model_row.get('CV_Std_Dev', 'N/A')})</li>
                <li>Strong Variance Capture (R²: {best_model_row['Test_R2']:.4f})</li>
            </ul>
        </div>
        <div style="flex:1; min-width:200px;">
            <strong style="color:var(--text-muted); text-transform:uppercase; font-size:0.8rem;">Computational Profile</strong>
            <ul style="margin-top:0.5rem; color:var(--text-secondary); font-size:0.9rem;">
                <li>Training Duration: {train_t:.2f} seconds</li>
                <li>Inference Latency: {pred_t:.4f} seconds</li>
                <li>Memory Footprint: {best_model_row.get('Model_Size_MB', 'N/A')} MB</li>
            </ul>
        </div>
    </div>
</div>
""", unsafe_allow_html=True)

# ── MODEL LEADERBOARD ──────────────────────────────────────────────────────────
st.markdown("<div class='section-divider'></div>", unsafe_allow_html=True)
st.markdown("### 🏅 Model Leaderboard")

# Prepare Leaderboard dataframe
df_lb = df_exp[['Model', 'Test_RMSE', 'Test_MAE', 'Test_R2', 'CV_Mean_RMSE', 'Train_Time_s']].copy()
df_lb.index = range(1, len(df_lb) + 1)
df_lb.index.name = "Rank"

def get_medal(rank):
    if rank == 1: return "🏆 1st"
    if rank == 2: return "🥈 2nd"
    if rank == 3: return "🥉 3rd"
    return f"#{rank}"

df_lb.insert(0, "Position", [get_medal(i) for i in df_lb.index])

st.dataframe(
    df_lb.style.highlight_min(subset=['Test_RMSE', 'Test_MAE', 'CV_Mean_RMSE'], color='rgba(46, 213, 115, 0.2)')
              .highlight_max(subset=['Test_R2'], color='rgba(46, 213, 115, 0.2)'),
    use_container_width=True
)

# ── INTERACTIVE VISUALISATIONS ─────────────────────────────────────────────────
st.markdown("<div class='section-divider'></div>", unsafe_allow_html=True)
st.markdown("### 📊 Performance Analytics")

c_viz1, c_viz2 = st.columns(2)

with c_viz1:
    # 1. RMSE Comparison
    st.markdown("#### Test RMSE (Lower is Better)")
    fig_rmse = px.bar(df_exp, x='Test_RMSE', y='Model', orientation='h', color='Test_RMSE', color_continuous_scale="Reds_r")
    fig_rmse.update_layout(plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)", font_color="white", yaxis={'categoryorder':'total descending'})
    st.plotly_chart(fig_rmse, use_container_width=True)
    
    # 3. R2 Comparison
    st.markdown("#### Test R² Score (Higher is Better)")
    fig_r2 = px.bar(df_exp.sort_values('Test_R2', ascending=False), x='Test_R2', y='Model', orientation='h', color='Test_R2', color_continuous_scale="Greens")
    fig_r2.update_layout(plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)", font_color="white", yaxis={'categoryorder':'total ascending'})
    st.plotly_chart(fig_r2, use_container_width=True)

with c_viz2:
    # 2. MAE Comparison
    st.markdown("#### Test MAE (Lower is Better)")
    fig_mae = px.bar(df_exp, x='Test_MAE', y='Model', orientation='h', color='Test_MAE', color_continuous_scale="Oranges_r")
    fig_mae.update_layout(plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)", font_color="white", yaxis={'categoryorder':'total descending'})
    st.plotly_chart(fig_mae, use_container_width=True)
    
    # 4. CV Score
    st.markdown("#### Cross Validation RMSE (Lower is Better)")
    fig_cv = px.bar(df_exp, x='CV_Mean_RMSE', y='Model', orientation='h', color='CV_Mean_RMSE', color_continuous_scale="Blues_r", error_x='CV_Std_Dev')
    fig_cv.update_layout(plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)", font_color="white", yaxis={'categoryorder':'total descending'})
    st.plotly_chart(fig_cv, use_container_width=True)

st.markdown("<br>", unsafe_allow_html=True)
c_viz3, c_viz4 = st.columns(2)

with c_viz3:
    # 6. Scatter: RMSE vs R2
    st.markdown("#### Performance Trade-off (RMSE vs R²)")
    fig_scatter = px.scatter(df_exp, x='Test_RMSE', y='Test_R2', color='Model', size='Train_Time_s', hover_name='Model', text='Model')
    fig_scatter.update_traces(textposition='top center')
    fig_scatter.update_layout(plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)", font_color="white")
    st.plotly_chart(fig_scatter, use_container_width=True)
    
with c_viz4:
    # 5. Radar Chart: Top 3 Models
    st.markdown("#### Top 3 Models Comparison")
    top_3 = df_exp.head(3)
    
    fig_radar = go.Figure()
    # Normalize metrics for radar (R2 is higher-better, RMSE/MAE lower-better)
    # We will just plot raw values but limit the axes, or invert axes for errors
    categories = ['Test RMSE', 'Test MAE', 'CV RMSE', 'Train Time (s/100)', 'Model Size (MB)']
    
    for _, row in top_3.iterrows():
        # Scale down train time / model size just so it fits on a unified radar scale visually
        t_time = row['Train_Time_s'] / 100 if row['Train_Time_s'] else 0
        m_size = row['Model_Size_MB'] if row['Model_Size_MB'] else 0
        if m_size > 5: m_size = 5 # cap for visual
        
        vals = [row['Test_RMSE'], row['Test_MAE'], row['CV_Mean_RMSE'], t_time, m_size]
        fig_radar.add_trace(go.Scatterpolar(
            r=vals,
            theta=categories,
            fill='toself',
            name=row['Model']
        ))
        
    fig_radar.update_layout(
        polar=dict(radialaxis=dict(visible=True, range=[0, max(top_3['Test_RMSE'].max()*1.5, 1.0)])),
        plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)", font_color="white",
        margin=dict(l=40, r=40, t=30, b=30)
    )
    st.plotly_chart(fig_radar, use_container_width=True)

# 8. Heatmap
st.markdown("#### Performance Summary Heatmap")
df_heat = df_exp[['Model', 'Test_RMSE', 'Test_MAE', 'Test_R2', 'CV_Mean_RMSE']].set_index('Model')
fig_hm = px.imshow(df_heat, text_auto=True, aspect="auto", color_continuous_scale="Viridis")
fig_hm.update_layout(plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)", font_color="white")
st.plotly_chart(fig_hm, use_container_width=True)

# ── ABLATION STUDY ─────────────────────────────────────────────────────────────
if not df_abl.empty:
    st.markdown("<div class='section-divider'></div>", unsafe_allow_html=True)
    st.markdown("### 🧩 Ablation Study")
    
    c_abl1, c_abl2 = st.columns([6, 4])
    
    with c_abl1:
        st.markdown("#### Feature Set Impact on RMSE")
        fig_abl = px.line(df_abl, x='Ablation_Step', y='Test_RMSE', markers=True, 
                          title="Incremental Feature Addition vs Error",
                          labels={'Ablation_Step': 'Feature Set', 'Test_RMSE': 'Test RMSE'})
        fig_abl.update_traces(line_color="#4f8ef7", marker=dict(size=10, color="#e50914"))
        fig_abl.update_layout(plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)", font_color="white")
        st.plotly_chart(fig_abl, use_container_width=True)
        
    with c_abl2:
        st.markdown("#### Step-by-Step Changes")
        df_abl_display = df_abl[['Ablation_Step', 'Feature_Count', 'Test_RMSE']].copy()
        df_abl_display['RMSE Change'] = df_abl_display['Test_RMSE'].diff().fillna(0)
        
        for _, row in df_abl_display.iterrows():
            step = row['Ablation_Step']
            rmse = row['Test_RMSE']
            chg = row['RMSE Change']
            
            if chg < 0:
                arrow = "🟢 Improved by"
                c_str = f"{abs(chg):.4f}"
            elif chg > 0:
                arrow = "🔴 Degraded by"
                c_str = f"{chg:.4f}"
            else:
                arrow = "⚪ Baseline"
                c_str = ""
                
            st.markdown(f"""
            <div style="background:var(--bg-surface); padding:1rem; border-radius:var(--radius-sm); border:1px solid var(--border); margin-bottom:0.5rem;">
                <div style="font-weight:700; font-size:1.1rem; color:var(--text-primary);">{step}</div>
                <div style="font-size:0.9rem; color:var(--text-muted); display:flex; justify-content:space-between; margin-top:0.4rem;">
                    <span>RMSE: {rmse:.4f}</span>
                    <span>{arrow} {c_str}</span>
                </div>
            </div>
            """, unsafe_allow_html=True)

# ── EXPERIMENT TIMELINE ────────────────────────────────────────────────────────
if 'Timestamp' in df_exp.columns:
    st.markdown("<div class='section-divider'></div>", unsafe_allow_html=True)
    st.markdown("### ⏱️ Experiment Timeline")
    
    df_time = df_exp[['Timestamp', 'Model', 'Test_RMSE']].sort_values('Timestamp')
    fig_time = px.scatter(df_time, x='Timestamp', y='Test_RMSE', color='Model', text='Model', size_max=15)
    fig_time.update_traces(marker=dict(size=12), textposition='top center')
    fig_time.update_layout(plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)", font_color="white")
    st.plotly_chart(fig_time, use_container_width=True)

# ── EXPORT ─────────────────────────────────────────────────────────────────────
st.markdown("<div class='section-divider'></div>", unsafe_allow_html=True)
st.markdown("### 📥 Export Reports")

c_exp1, c_exp2 = st.columns(2)
with c_exp1:
    csv_buffer = io.StringIO()
    df_exp.to_csv(csv_buffer, index=False)
    st.download_button("📊 Download Full Experiments (CSV)", data=csv_buffer.getvalue(), file_name="experiment_logs.csv", mime="text/csv", use_container_width=True)

with c_exp2:
    txt_str = f"MODEL LEADERBOARD REPORT\n========================\n\nBest Model: {best_model_name}\nLowest RMSE: {lowest_rmse:.4f}\n\nRankings:\n"
    for idx, row in df_lb.iterrows():
        txt_str += f"{idx}. {row['Model']} (RMSE: {row['Test_RMSE']:.4f})\n"
    st.download_button("📄 Download Leaderboard Summary (TXT)", data=txt_str, file_name="leaderboard_summary.txt", mime="text/plain", use_container_width=True)
