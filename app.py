import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from sklearn.metrics import confusion_matrix

from ml.visualization import (
    chart_layout, show_distribution, show_correlation,
    show_scatter, show_categorical, show_time_trend,
    show_actual_vs_predicted,
)
from ml import DataAnalyzer, ModelTrainer, Predictor

# Page Configuration
st.set_page_config(
    page_title="AutoInsight",
    page_icon="🌸",
    layout="wide",
    initial_sidebar_state="expanded"
)

#css
st.markdown("""
<style>
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
header {visibility: hidden;}
.stDeployButton {display: none;}
[data-testid="stToolbar"] {display: none;}
[data-testid="stDecoration"] {display: none;}

.stApp { background: #fff9fc; }
.main .block-container { padding-top: 2rem; padding-bottom: 3rem; max-width: 1400px; }
section[data-testid="stSidebar"] { background: #fff0f6; border-right: 1px solid #f7d8e6; }

/* Typography */
.app-title { font-size: 2.8rem; font-weight: 700; color: #7b4960; margin-bottom: 0.2rem; }
.app-subtitle { font-size: 1.05rem; color: #9b7184; margin-bottom: 2rem; }
.section-title { font-size: 1.45rem; font-weight: 650; color: #704459; margin-top: 1.5rem; margin-bottom: 1rem; }

/* Custom Metric Cards */
.metric-card { background: white; border: 1px solid #f5dce7; border-radius: 18px; padding: 1.25rem 1.4rem; box-shadow: 0 5px 18px rgba(180, 110, 140, 0.08); min-height: 115px; transition: transform 0.2s ease, box-shadow 0.2s ease; }
.metric-card:hover { transform: translateY(-3px); box-shadow: 0 8px 25px rgba(180, 110, 140, 0.15); }
.metric-icon { font-size: 1.4rem; margin-bottom: 0.3rem; }
.metric-label { font-size: 0.85rem; color: #a27b8d; }
.metric-value { font-size: 1.1rem; font-weight: 700; color: #704459; word-break: break-all; }

/* Info Box */
.info-box { background: #fff4f8; border: 1px solid #f5dce7; border-radius: 16px; padding: 1rem 1.2rem; color: #7b5969; margin-bottom: 1rem; }


[data-testid="stFileUploader"] {
    background: white;
    border-radius: 16px;
    padding: 0.8rem;
    border: 2px dashed #e6a9c3;
    box-shadow: 0 4px 15px rgba(180, 110, 140, 0.05);
}
[data-testid="stFileUploader"] section {
    border: none !important;
    background: transparent !important;
    padding: 0 !important;
}
[data-testid="stFileUploader"] section > div {
    padding: 0 !important;
}
[data-testid="stFileUploader"] label {
    background: #fff0f6 !important;
    border: none !important;
    color: #704459 !important;
    font-weight: 600 !important;
    border-radius: 10px !important;
    padding: 0.5rem 1rem !important;
    font-size: 0.9rem !important;
}
[data-testid="stFileUploader"] label:hover {
    background: #f8dce8 !important;
}
[data-testid="stFileUploader"] button {
    background: transparent !important;
    color: #704459 !important;
}

div[data-testid="stSelectbox"] > div > div {
    background-color: white !important;
    border: 1px solid #e5b3c8 !important;
    border-radius: 10px !important;
    color: #704459 !important;
}

div[data-testid="stSelectbox"] span {
    color: #704459 !important;
}

div[data-testid="stSelectbox"] svg {
    fill: #a0527d !important;
}

div[data-testid="stSelectbox"] > div > div:focus-within {
    border: 1px solid #d99bb6 !important;
    box-shadow: 0 0 0 3px rgba(217, 155, 182, 0.2) !important;
}

div[data-testid="stNumberInput"] input {
    background-color: white !important;
    border: 1px solid #e5b3c8 !important;
    border-radius: 10px !important;
    color: #704459 !important;
}

/* Tabs & Buttons */
.stTabs [data-baseweb="tab-list"] { gap: 8px; }
.stTabs [data-baseweb="tab"] { background: #fff1f6; border-radius: 10px 10px 0 0; padding: 0.6rem 1.2rem; color: #85546a; }
.stTabs [aria-selected="true"] { background: #f6d8e5 !important; color: #6d4055 !important; }
.stButton > button { border-radius: 12px; border: 1px solid #e5b3c8; background: #f8dce8; color: #704459; font-weight: 600; transition: all 0.2s ease; }
.stButton > button:hover { background: #f3cbdc; border-color: #d99bb6; color: #60384b; transform: scale(1.02); }

p, label { color: #765666; }
.footer { text-align: center; margin-top: 3rem; padding: 1.5rem; color: #a27b8d; font-size: 0.85rem; }
.modebar { display: none !important; }
/* Pink table header – matches your UI */
:root {
    --st-dataframe-header-background-color: #f8dce8 !important;
}
</style>
""", unsafe_allow_html=True)

#session
def initialize_session_state():
    defaults = {
        'df': None, 'file_name': None,
        'reg_models': {}, 'reg_results': pd.DataFrame(), 'reg_target_selected': None,
        'reg_y_test': None, 'reg_predictions': {}, 'reg_best_model': None,
        'class_models': {}, 'class_results': pd.DataFrame(), 'class_target_selected': None,
        'class_encoder': None, 'class_y_test': None, 'class_predictions': {}, 'class_best_model': None
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


initialize_session_state()

def style_dataframe(df):
    return df.style.set_table_styles([
        {
            'selector': 'thead th',
            'props': [
                ('background-color', '#f8dce8'),
                ('color', '#704459'),
                ('font-weight', 'bold'),
                ('border-bottom', '2px solid #e5b3c8')
            ]
        }
    ])

# Helpers
def render_sidebar() -> str:
    with st.sidebar:
        st.markdown('<div style="text-align:center; font-size:2.4rem;">🌸</div>', unsafe_allow_html=True)
        st.markdown(
            '<div style="text-align:center; font-size:1.45rem; font-weight:700; color:#704459;">AutoInsight</div>',
            unsafe_allow_html=True)
        st.markdown(
            '<div style="text-align:center; color:#9b7184; font-size:0.85rem; margin-bottom:2rem;">Your intelligent data companion</div>',
            unsafe_allow_html=True)

        st.markdown("### 🌷 Navigation")
        page = st.radio("Navigation",
                        ["Overview", "Visualizations", "Regression Models", "Regression Prediction",
                         "Classification Models", "Classification Prediction"],
                        label_visibility="collapsed")

        st.markdown("---")
        st.markdown("### ✨ About")
        st.markdown(
            "**AutoInsight** explores your dataset, creates visualizations, and compares ML models automatically. <br><br><small>Made with Python & Streamlit 🌸</small>",
            unsafe_allow_html=True)
        return page


def handle_file_upload():
    uploaded_file = st.file_uploader("📂 Upload your CSV dataset", type=["csv"])
    if uploaded_file is not None and st.session_state.file_name != uploaded_file.name:
        try:
            st.session_state.df = pd.read_csv(uploaded_file)
            st.session_state.file_name = uploaded_file.name

            st.session_state.reg_models = {}
            st.session_state.reg_results = pd.DataFrame()
            st.session_state.reg_target_selected = None
            st.session_state.reg_y_test = None
            st.session_state.reg_predictions = {}
            st.session_state.reg_best_model = None

            st.session_state.class_models = {}
            st.session_state.class_results = pd.DataFrame()
            st.session_state.class_target_selected = None
            st.session_state.class_encoder = None
            st.session_state.class_y_test = None
            st.session_state.class_predictions = {}
            st.session_state.class_best_model = None

        except Exception as e:
            st.error(f"Unable to read CSV file: {e}")
            st.stop()


# Overview Page
def render_overview(df: pd.DataFrame):
    st.markdown('<div class="app-title">AutoInsight 🌸</div>', unsafe_allow_html=True)
    st.markdown('<div class="app-subtitle">Explore your data beautifully. Discover insights effortlessly.</div>',
                unsafe_allow_html=True)

    st.markdown('<div class="section-title">Quick Stats</div>', unsafe_allow_html=True)
    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown(f"""
            <div class="metric-card">
                <div class="metric-icon">📂</div>
                <div class="metric-label">File Name</div>
                <div class="metric-value" style="font-size: 1.1rem; word-break: break-all;">
                    {st.session_state.file_name}
                </div>
            </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown(f"""
            <div class="metric-card">
                <div class="metric-icon">💾</div>
                <div class="metric-label">Memory Usage</div>
                <div class="metric-value" style="font-size: 1.1rem;">
                    {df.memory_usage(deep=True).sum() / (1024 * 1024):.2f} MB
                </div>
            </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown(f"""
            <div class="metric-card">
                <div class="metric-icon">⚙️</div>
                <div class="metric-label">Data Types</div>
                <div class="metric-value" style="font-size: 1.1rem;">
                    {len(df.dtypes.unique())} Types
                </div>
            </div>
        """, unsafe_allow_html=True)


    st.markdown("### 💡 What should you predict?")
    numeric_targets = df.select_dtypes(include=np.number).columns.tolist()
    categorical_targets = df.select_dtypes(exclude=np.number).columns.tolist()
    low_cardinality = [col for col in df.columns if df[col].nunique() <= 10 and col not in categorical_targets]

    classification_examples = ', '.join((categorical_targets + low_cardinality)[:3])
    regression_examples = ', '.join(numeric_targets[:3])

    col1, col2 = st.columns(2)

    with col1:
        if classification_examples:
            st.markdown(f"""
            <div style="background: white; border: 1px solid #f5dce7; border-radius: 16px; padding: 1rem 1.2rem; box-shadow: 0 4px 12px rgba(180, 110, 140, 0.06); height: 100%;">
                <div style="font-size: 1.1rem; font-weight: 700; color: #704459; margin-bottom: 0.5rem;">🎯 Classification</div>
                <div style="color: #a27b8d; font-size: 0.85rem; line-height: 1.5;">Best for predicting categories. Try columns like:</div>
                <div style="background: #fff0f6; border-radius: 8px; padding: 0.4rem 0.6rem; margin-top: 0.5rem; color: #704459; font-weight: 600; font-size: 0.85rem;">{classification_examples}</div>
            </div>
            """, unsafe_allow_html=True)

    with col2:
        if regression_examples:
            st.markdown(f"""
            <div style="background: white; border: 1px solid #f5dce7; border-radius: 16px; padding: 1rem 1.2rem; box-shadow: 0 4px 12px rgba(180, 110, 140, 0.06); height: 100%;">
                <div style="font-size: 1.1rem; font-weight: 700; color: #704459; margin-bottom: 0.5rem;">📈 Regression</div>
                <div style="color: #a27b8d; font-size: 0.85rem; line-height: 1.5;">Best for predicting continuous numbers. Try columns like:</div>
                <div style="background: #fff0f6; border-radius: 8px; padding: 0.4rem 0.6rem; margin-top: 0.5rem; color: #704459; font-weight: 600; font-size: 0.85rem;">{regression_examples}</div>
            </div>
            """, unsafe_allow_html=True)

    # Data Preview
    st.markdown('<div class="section-title">Data Preview</div>', unsafe_allow_html=True)
    max_rows = min(50, len(df))
    preview_rows = st.slider("Rows to display", min(5, max_rows), max_rows, min(10, max_rows))
    st.dataframe(style_dataframe(df.head(preview_rows)), use_container_width=True, hide_index=True)

    # Column Information
    st.markdown('<div class="section-title">Column Information</div>', unsafe_allow_html=True)
    st.dataframe(style_dataframe(DataAnalyzer.get_column_info(df)), use_container_width=True, hide_index=True)


    # Statistical Summary
    st.markdown('<div class="section-title">Statistical Summary</div>', unsafe_allow_html=True)

    tab1, tab2 = st.tabs(["📊 Numeric", "🔤 Categorical"])
    with tab1:
        numeric_summary = DataAnalyzer.get_numeric_summary(df)
        if not numeric_summary.empty:
            st.dataframe(style_dataframe(numeric_summary), use_container_width=True, hide_index=False)
        else:
            st.info("No numeric columns found.")

    with tab2:
        categorical_summary = DataAnalyzer.get_categorical_summary(df)
        if not categorical_summary.empty:
            st.dataframe(style_dataframe(categorical_summary), use_container_width=True, hide_index=False)
        else:
            st.info("No categorical columns found.")



# Visualizations Page
def render_visualizations(df: pd.DataFrame):
    st.markdown('<div class="app-title">Visualizations 🌸</div>', unsafe_allow_html=True)
    st.markdown('<div class="app-subtitle">Discover patterns and relationships hidden inside your dataset.</div>',
                unsafe_allow_html=True)

    numeric_columns = df.select_dtypes(include=np.number).columns.tolist()
    categorical_columns = df.select_dtypes(exclude=np.number).columns.tolist()
    datetime_columns = DataAnalyzer.detect_datetime_columns(df)

    show_distribution(df, numeric_columns)
    show_correlation(df, numeric_columns)
    show_scatter(df, numeric_columns)
    show_categorical(df, categorical_columns)
    show_time_trend(df, datetime_columns, numeric_columns)


# Regression Models Page
def render_regression_models(df: pd.DataFrame):
    st.markdown('<div class="app-title">Regression Models 📈</div>', unsafe_allow_html=True)
    st.markdown('<div class="app-subtitle">Train and compare models to predict continuous numeric values.</div>',
                unsafe_allow_html=True)

    numeric_targets = df.select_dtypes(include=np.number).columns.tolist()
    if not numeric_targets:
        st.warning("No numeric columns found for regression.")
        return

    st.markdown('<div class="section-title">Model Setup</div>', unsafe_allow_html=True)
    col1, col2 = st.columns([2, 1])
    with col1:
        target = st.selectbox("Choose the target column (Numeric)", numeric_targets, key="reg_target_widget")
    with col2:
        test_size = st.slider("Test data", 0.1, 0.4, 0.2, 0.05, key="reg_test_size")

    if st.button("🌸 Train Regression Models", use_container_width=True, key="train_reg"):
        with st.spinner("Training regression models..."):
            try:
                trainer = ModelTrainer(df, target, test_size)
                trained_models, results, best_model, task_type, encoder = trainer.train()

                st.session_state.reg_models = trained_models
                st.session_state.reg_results = results
                st.session_state.reg_target_selected = target
                st.session_state.reg_y_test = trainer.y_test_encoded
                st.session_state.reg_predictions = trainer.predictions
                st.session_state.reg_best_model = best_model

                if results.empty:
                    st.error("❌ Training completed but produced no results. Check your data for NaN values.")
                else:
                    st.success(f"✅ Training complete! Best model: {best_model}")

            except Exception as e:
                st.error(f"❌ Training failed! Error: {str(e)}")
                return

    results = st.session_state.reg_results
    if results is None or results.empty:
        return

    csv = results.to_csv(index=False).encode('utf-8')
    st.download_button("📥 Download Results as CSV", csv, "regression_results.csv", "text/csv")

    st.markdown('<div class="section-title">Performance Comparison</div>', unsafe_allow_html=True)
    display_df = results.copy()
    for col in ["R² Score", "RMSE", "MAE"]:
        if col in display_df.columns: display_df[col] = display_df[col].round(4)

    st.dataframe(style_dataframe(display_df), use_container_width=True, hide_index=True)

    st.markdown(f"""<div class="info-box">⭐ <b>Best Model:</b> {st.session_state.reg_best_model}</div>""",
                unsafe_allow_html=True)

    metric = "R² Score"
    if metric in results.columns:
        chart_df = results.sort_values(metric, ascending=False)
        fig = px.bar(chart_df, x="Model", y=metric, title=f"Model Performance — {metric}",
                     color_discrete_sequence=['#d99bb6'])
        st.plotly_chart(chart_layout(fig), use_container_width=True)

    if st.session_state.reg_best_model in st.session_state.reg_predictions:
        st.markdown('<div class="section-title">📉 Residuals Analysis</div>', unsafe_allow_html=True)
        residuals = st.session_state.reg_y_test - st.session_state.reg_predictions[st.session_state.reg_best_model]
        fig = px.scatter(x=st.session_state.reg_predictions[st.session_state.reg_best_model], y=residuals,
                         title=f"Residuals for {st.session_state.reg_best_model}",
                         labels={'x': 'Predicted Values', 'y': 'Residuals'}, color_discrete_sequence=['#a0527d'])
        fig.add_hline(y=0, line_dash="dash", line_color="#704459")
        st.plotly_chart(chart_layout(fig), use_container_width=True)

    # Actual vs Predicted for best model
    if st.session_state.reg_best_model in st.session_state.reg_predictions:
        st.markdown('<div class="section-title">📊 Actual vs Predicted</div>', unsafe_allow_html=True)
        show_actual_vs_predicted(
            st.session_state.reg_y_test,
            st.session_state.reg_predictions[st.session_state.reg_best_model],
            st.session_state.reg_best_model
        )



# Classification Models Page
def render_classification_models(df: pd.DataFrame):
    st.markdown('<div class="app-title">Classification Models 🎯</div>', unsafe_allow_html=True)
    st.markdown('<div class="app-subtitle">Train and compare models to predict categorical classes.</div>',
                unsafe_allow_html=True)

    categorical_targets = df.select_dtypes(exclude=np.number).columns.tolist()
    low_cardinality = [col for col in df.columns if df[col].nunique() <= 10 and col not in categorical_targets]
    all_targets = categorical_targets + low_cardinality

    if not all_targets:
        st.warning("No suitable categorical columns found for classification.")
        return

    st.markdown('<div class="section-title">Model Setup</div>', unsafe_allow_html=True)
    col1, col2 = st.columns([2, 1])
    with col1:
        target = st.selectbox("Choose the target column (Categorical)", all_targets, key="class_target_widget")
    with col2:
        test_size = st.slider("Test data", 0.1, 0.4, 0.2, 0.05, key="class_test_size")

    if st.button("🌸 Train Classification Models", use_container_width=True, key="train_class"):
        with st.spinner("Training classification models..."):
            try:
                trainer = ModelTrainer(df, target, test_size)
                trained_models, results, best_model, task_type, encoder = trainer.train()

                st.session_state.class_models = trained_models
                st.session_state.class_results = results
                st.session_state.class_target_selected = target
                st.session_state.class_encoder = encoder
                st.session_state.class_y_test = trainer.y_test_encoded
                st.session_state.class_predictions = trainer.predictions
                st.session_state.class_best_model = best_model

                if results.empty:
                    st.error("❌ Training completed but produced no results. Check your data for NaN values.")
                else:
                    st.success(f"✅ Training complete! Best model: {best_model}")

            except Exception as e:
                st.error(f"❌ Training failed! Error: {str(e)}")
                return

    results = st.session_state.class_results
    if results is None or results.empty:
        return

    csv = results.to_csv(index=False).encode('utf-8')
    st.download_button("📥 Download Results as CSV", csv, "classification_results.csv", "text/csv")

    st.markdown('<div class="section-title">Performance Comparison</div>', unsafe_allow_html=True)
    display_df = results.copy()
    for col in ["Accuracy", "Precision", "Recall", "F1 Score"]:
        if col in display_df.columns: display_df[col] = display_df[col].round(4)

    st.dataframe(style_dataframe(display_df), use_container_width=True, hide_index=True)

    st.markdown(f"""<div class="info-box">⭐ <b>Best Model:</b> {st.session_state.class_best_model}</div>""",
                unsafe_allow_html=True)

    metric = "F1 Score"
    if metric in results.columns:
        chart_df = results.sort_values(metric, ascending=False)
        fig = px.bar(chart_df, x="Model", y=metric, title=f"Model Performance — {metric}",
                     color_discrete_sequence=['#d99bb6'])
        st.plotly_chart(chart_layout(fig), use_container_width=True)

    st.markdown('<div class="section-title">🔍 Confusion Matrix</div>', unsafe_allow_html=True)
    if st.session_state.class_best_model in st.session_state.class_predictions:
        cm = confusion_matrix(st.session_state.class_y_test,
                              st.session_state.class_predictions[st.session_state.class_best_model])
        fig = px.imshow(cm, text_auto=True, aspect="auto",
                        title=f"Confusion Matrix for {st.session_state.class_best_model}",
                        labels=dict(x="Predicted", y="Actual"), color_continuous_scale=['#fff0f6', '#a0527d'])
        fig.update_layout(coloraxis_showscale=False)
        st.plotly_chart(chart_layout(fig), use_container_width=True)


# Regression Prediction Page
def render_regression_prediction(df: pd.DataFrame):
    st.markdown('<div class="app-title">Regression Prediction 📈</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="app-subtitle">Predict continuous numeric values using your trained regression models.</div>',
        unsafe_allow_html=True)

    if not st.session_state.reg_models or st.session_state.reg_target_selected is None:
        st.markdown(
            """<div class="info-box">📈 Train your models first from the <b>Regression Models</b> section.</div>""",
            unsafe_allow_html=True)
        return

    target = st.session_state.reg_target_selected
    model_names = list(st.session_state.reg_models.keys())
    default_model = st.session_state.reg_best_model if st.session_state.reg_best_model in model_names else model_names[
        0]

    model_name = st.selectbox("Choose regression model", model_names, index=model_names.index(default_model))
    model = st.session_state.reg_models[model_name]

    st.markdown('<div class="section-title">Enter Feature Values</div>', unsafe_allow_html=True)
    input_configs = Predictor.get_input_widgets(df, target)
    input_data = {}
    columns = st.columns(2)

    for idx, (col, config) in enumerate(input_configs.items()):
        with columns[idx % 2]:
            if config['type'] == 'numeric':
                input_data[col] = st.number_input(col, value=config['default'])
            else:
                input_data[col] = st.selectbox(col, config['values'])

    if st.button("📈 Make Regression Prediction", use_container_width=True):
        prediction, success = Predictor.make_prediction(model, input_data, "Regression", None)
        if success:
            st.markdown(
                f"""<div class="metric-card" style="text-align:center; margin-top:1.5rem;"><div class="metric-icon">📈</div><div class="metric-label">Predicted {target}</div><div class="metric-value">{prediction:.4f}</div></div>""",
                unsafe_allow_html=True)
        else:
            st.error(f"Prediction failed: {prediction}")


# Classification Prediction Page
def render_classification_prediction(df: pd.DataFrame):
    st.markdown('<div class="app-title">Classification Prediction 🎯</div>', unsafe_allow_html=True)
    st.markdown('<div class="app-subtitle">Predict categorical classes using your trained classification models.</div>',
                unsafe_allow_html=True)

    if not st.session_state.class_models or st.session_state.class_target_selected is None:
        st.markdown(
            """<div class="info-box">🎯 Train your models first from the <b>Classification Models</b> section.</div>""",
            unsafe_allow_html=True)
        return

    target = st.session_state.class_target_selected
    model_names = list(st.session_state.class_models.keys())
    default_model = st.session_state.class_best_model if st.session_state.class_best_model in model_names else \
    model_names[0]

    model_name = st.selectbox("Choose classification model", model_names, index=model_names.index(default_model))
    model = st.session_state.class_models[model_name]

    st.markdown('<div class="section-title">Enter Feature Values</div>', unsafe_allow_html=True)
    input_configs = Predictor.get_input_widgets(df, target)
    input_data = {}
    columns = st.columns(2)

    for idx, (col, config) in enumerate(input_configs.items()):
        with columns[idx % 2]:
            if config['type'] == 'numeric':
                input_data[col] = st.number_input(col, value=config['default'])
            else:
                input_data[col] = st.selectbox(col, config['values'])

    if st.button("🎯 Make Classification Prediction", use_container_width=True):
        prediction, success = Predictor.make_prediction(model, input_data, "Classification",
                                                        st.session_state.class_encoder)
        if success:
            st.markdown(
                f"""<div class="metric-card" style="text-align:center; margin-top:1.5rem;"><div class="metric-icon">🎯</div><div class="metric-label">Predicted {target}</div><div class="metric-value">{prediction}</div></div>""",
                unsafe_allow_html=True)
        else:
            st.error(f"Prediction failed: {prediction}")
# Main
def main():
    page = render_sidebar()
    handle_file_upload()

    df = st.session_state.df

    if df is None:
        st.markdown('<div class="app-title">AutoInsight 🌸</div>', unsafe_allow_html=True)
        st.markdown('<div class="app-subtitle">Explore your data beautifully. Discover insights effortlessly.</div>',
                    unsafe_allow_html=True)
        st.markdown(
            """<div class="info-box">🌷 <b>Welcome to AutoInsight!</b><br>Upload a CSV file above and let AutoInsight explore your data automatically.</div>""",
            unsafe_allow_html=True)
        st.markdown("### What AutoInsight can do")
        col1, col2, col3 = st.columns(3)
        features = [("📊", "Explore", "Understand your dataset"), ("📈", "Visualize", "Discover hidden patterns"),
                    ("🤖", "Predict", "Build and compare models")]
        for col, (icon, title, desc) in zip([col1, col2, col3], features):
            with col:
                st.markdown(
                    f"""<div class="metric-card"><div class="metric-icon">{icon}</div><div class="metric-label">{title}</div><div style="color:#704459; font-weight:600;">{desc}</div></div>""",
                    unsafe_allow_html=True)
        return

    if page == "Overview":
        render_overview(df)
    elif page == "Visualizations":
        render_visualizations(df)
    elif page == "Regression Models":
        render_regression_models(df)
    elif page == "Regression Prediction":
        render_regression_prediction(df)
    elif page == "Classification Models":
        render_classification_models(df)
    elif page == "Classification Prediction":
        render_classification_prediction(df)

    st.markdown("""<div class="footer">🌸 AutoInsight • Automated Data Analysis • Built with Streamlit</div>""",
                unsafe_allow_html=True)

if __name__ == "__main__":
    main()