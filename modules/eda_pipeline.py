import pandas as pd
import streamlit as st
from api_client import run_csv_pipeline_via_api


def render_eda_dashboard():
    st.markdown("""
        <div style="background: linear-gradient(135deg, #0F172A 0%, #1E293B 100%); padding: 2rem; border-radius: 16px; color: white; margin-bottom: 2rem;">
            <h1 style="color:white; margin:0; font-size:2.2rem;">📊 Exploratory Data Analysis & CSV Pipeline</h1>
            <p style="color:#CBD5E1; margin-top:0.4rem;">Automatic GitHub CSV extraction, schema validation, cleaning and agronomic analytics</p>
        </div>
    """, unsafe_allow_html=True)
    st.caption("Source: database/crop_recommendation.csv committed in this GitHub repository. No CSV or PlantVillage ZIP upload is needed for this tabular pipeline.")

    if st.button("🚀 Run Pipeline", type="primary", key="repository_csv_pipeline"):
        try:
            with st.spinner("Reading the repository CSV and validating its schema..."):
                df, metadata = run_csv_pipeline_via_api()
            st.session_state["crop_pipeline_df"] = df
            st.session_state["crop_pipeline_metadata"] = metadata
            st.success("CSV extraction, validation and cleaning completed.")
        except Exception as exc:
            st.error(f"CSV pipeline failed: {exc}")

    df = st.session_state.get("crop_pipeline_df")
    metadata = st.session_state.get("crop_pipeline_metadata")
    if df is None:
        st.info("Click Run Pipeline to automatically load the committed repository CSV.")
        return

    a, b, c = st.columns(3)
    a.metric("Source rows", f'{metadata["raw_rows"]:,}')
    b.metric("Clean rows", f'{metadata["clean_rows"]:,}')
    c.metric("Crop classes", len(metadata["classes"]))
    st.write("**Extracted and cleaned dataset**")
    st.dataframe(df.head(50), use_container_width=True)
    st.download_button("Download cleaned CSV", df.to_csv(index=False), "crop_recommendation_clean.csv", "text/csv")

    st.markdown("---")
    st.subheader("Exploratory Data Analysis")
    left, right = st.columns(2)
    with left:
        st.write("Crop class distribution")
        st.bar_chart(df["label"].value_counts().rename_axis("Crop").to_frame("Records"))
    with right:
        st.write("Numeric feature correlations")
        numeric = df.select_dtypes(include="number")
        if not numeric.empty:
            st.dataframe(numeric.corr().round(2), use_container_width=True)
    st.write("**Feature summary**")
    st.dataframe(df.describe(include="all").transpose(), use_container_width=True)
    st.write("**Missing values after extraction**")
    st.dataframe(pd.DataFrame({"Missing values": df.isna().sum()}), use_container_width=True)
