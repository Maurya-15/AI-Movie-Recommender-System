import streamlit as st
import pandas as pd
import plotly.express as px

def render_movie_dashboard(csv_df):
    if csv_df.empty:
        st.warning("Advanced analytics requires the `tmdb_5000_movies.csv` file, which wasn't found or is invalid.")
        return

    st.markdown("## Interactive Movie Analytics Dashboard 📊")
    
    # --- Top Level Metrics ---
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(f'<div class="metric-card"><div class="metric-value">{len(csv_df)}</div><div class="metric-label">Total Movies</div></div>', unsafe_allow_html=True)
    with c2:
        avg_rating = round(csv_df['vote_average'].mean(), 1)
        st.markdown(f'<div class="metric-card"><div class="metric-value">{avg_rating} ⭐</div><div class="metric-label">Avg Rating</div></div>', unsafe_allow_html=True)
    with c3:
        avg_runtime = round(csv_df['runtime'].mean())
        st.markdown(f'<div class="metric-card"><div class="metric-value">{avg_runtime}m</div><div class="metric-label">Avg Runtime</div></div>', unsafe_allow_html=True)
    with c4:
        total_revenue = csv_df['revenue'].sum() / 1_000_000_000 # Billions
        st.markdown(f'<div class="metric-card"><div class="metric-value">${total_revenue:.1f}B</div><div class="metric-label">Global Box Office</div></div>', unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    
    # --- Charts ---
    c_left, c_right = st.columns(2)
    
    with c_left:
        # 1. Rating Distribution
        st.subheader("Rating Distribution")
        fig1 = px.histogram(csv_df, x="vote_average", nbins=20, 
                            color_discrete_sequence=['#e50914'])
        fig1.update_layout(plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)", font_color="white")
        st.plotly_chart(fig1, use_container_width=True)
        
        # 2. Runtime vs Rating (Scatter)
        st.subheader("Runtime vs Rating")
        filtered_df = csv_df[(csv_df['runtime'] > 0) & (csv_df['runtime'] < 250)]
        fig2 = px.scatter(filtered_df, x="runtime", y="vote_average", opacity=0.4,
                          color_discrete_sequence=['#9ba4b5'])
        fig2.update_layout(plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)", font_color="white")
        st.plotly_chart(fig2, use_container_width=True)

    with c_right:
        # 3. Movies over Years
        st.subheader("Release Timeline")
        csv_df['release_year'] = pd.to_datetime(csv_df['release_date'], errors='coerce').dt.year
        year_counts = csv_df['release_year'].value_counts().reset_index()
        year_counts.columns = ['Year', 'Count']
        year_counts = year_counts.sort_values('Year')
        
        fig3 = px.line(year_counts[year_counts['Year'] > 1950], x='Year', y='Count',
                       line_shape='spline', render_mode='svg')
        fig3.update_traces(line_color='#e50914', line_width=3)
        fig3.update_layout(plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)", font_color="white", yaxis_title="Number of Movies")
        st.plotly_chart(fig3, use_container_width=True)
        
        # 4. Top Languages
        st.subheader("Language Distribution")
        lang_counts = csv_df['original_language'].value_counts().head(10).reset_index()
        lang_counts.columns = ['Language', 'Count']
        fig4 = px.pie(lang_counts, names='Language', values='Count', hole=0.4, 
                      color_discrete_sequence=px.colors.sequential.Reds_r)
        fig4.update_layout(plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)", font_color="white")
        st.plotly_chart(fig4, use_container_width=True)
