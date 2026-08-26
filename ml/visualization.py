import streamlit as st
import pandas as pd
import plotly.express as px
#chart theme
def chart_layout(fig):
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#704459", family="Segoe UI", size=12),
        title_font=dict(color="#704459", size=15),
        margin=dict(l=10, r=10, t=40, b=10),
        colorway=["#f8dce8", "#e5b3c8", "#d99bb6", "#c78ba3", "#b76e8a", "#a0527d"]
    )
    fig.update_xaxes(showgrid=False, zeroline=False)
    fig.update_yaxes(showgrid=False, zeroline=False)
    return fig

#distribution hist
def show_distribution(df: pd.DataFrame, numeric_columns: list):
    if not numeric_columns:
        return

    st.markdown('<div class="section-title">📊 Data Distribution</div>', unsafe_allow_html=True)
    selected_column = st.selectbox("Choose a numeric feature", numeric_columns, key="dist_col")

    fig = px.histogram(df, x=selected_column, nbins=30,
                       title=f"Distribution of {selected_column}",
                       color_discrete_sequence=['#e5b3c8'])
    st.plotly_chart(chart_layout(fig), use_container_width=True)

#Correlation Heatmap
def show_correlation(df: pd.DataFrame, numeric_columns: list):
    if len(numeric_columns) < 2:
        return

    st.markdown('<div class="section-title">💗 Correlation Analysis</div>', unsafe_allow_html=True)
    correlation = df[numeric_columns].corr()

    fig = px.imshow(correlation, text_auto=".2f", aspect="auto",
                    title="Correlation Matrix",
                    color_continuous_scale=['#f8dce8', '#ffffff', '#d99bb6'])
    fig.update_layout(coloraxis_showscale=False)
    st.plotly_chart(chart_layout(fig), use_container_width=True)

#scatter plot
def show_scatter(df: pd.DataFrame, numeric_columns: list):
    if len(numeric_columns) < 2:
        return

    st.markdown('<div class="section-title">🔗 Feature Relationships</div>', unsafe_allow_html=True)
    col1, col2 = st.columns(2)

    with col1:
        x_column = st.selectbox("X-axis", numeric_columns, key="scatter_x")
    with col2:
        y_options = [col for col in numeric_columns if col != x_column]
        y_column = st.selectbox("Y-axis", y_options, key="scatter_y")

    fig = px.scatter(df, x=x_column, y=y_column,
                     title=f"{x_column} vs {y_column}",
                     color_discrete_sequence=['#a0527d'])
    st.plotly_chart(chart_layout(fig), use_container_width=True)

#Categorical Count Plot
def show_categorical(df: pd.DataFrame, categorical_columns: list):
    if not categorical_columns:
        return

    st.markdown('<div class="section-title">🔤 Categorical Analysis</div>', unsafe_allow_html=True)
    selected_category = st.selectbox("Choose a categorical feature", categorical_columns, key="cat_col")

    counts = df[selected_category].fillna("Missing").value_counts().head(15).reset_index()
    counts.columns = [selected_category, "Count"]

    fig = px.bar(counts, x=selected_category, y="Count",
                 title=f"Top Categories in {selected_category}",
                 color='Count', color_continuous_scale=['#fff0f6', '#d99bb6'])
    st.plotly_chart(chart_layout(fig), use_container_width=True)

#Time Series Trend
def show_time_trend(df: pd.DataFrame, datetime_columns: list, numeric_columns: list):
    if not datetime_columns or not numeric_columns:
        return

    st.markdown('<div class="section-title">📈 Time Series Trends</div>', unsafe_allow_html=True)
    col1, col2 = st.columns(2)

    with col1:
        date_col = st.selectbox("Date column", datetime_columns, key="date_col")
    with col2:
        val_col = st.selectbox("Value column", numeric_columns, key="val_col")

    trend_df = df[[date_col, val_col]].copy()
    trend_df[date_col] = pd.to_datetime(trend_df[date_col], errors='coerce')
    trend_df = trend_df.dropna().sort_values(date_col)

    fig = px.line(trend_df, x=date_col, y=val_col,
                  title=f"{val_col} Over Time",
                  color_discrete_sequence=['#a0527d'])
    st.plotly_chart(chart_layout(fig), use_container_width=True)

#Actual vs Predicted (Regression)
def show_actual_vs_predicted(y_actual, y_pred, model_name):
    fig = px.scatter(x=y_actual, y=y_pred,
                     title=f"Actual vs Predicted for {model_name}",
                     labels={'x': 'Actual Values', 'y': 'Predicted Values'},
                     color_discrete_sequence=['#a0527d'])

    # diagonal line
    min_val = min(y_actual.min(), y_pred.min())
    max_val = max(y_actual.max(), y_pred.max())
    fig.add_shape(type="line", x0=min_val, y0=min_val, x1=max_val, y1=max_val,
                  line=dict(color="#704459", dash="dash"))

    st.plotly_chart(chart_layout(fig), use_container_width=True)


