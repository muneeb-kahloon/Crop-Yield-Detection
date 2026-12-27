import pandas as pd
import streamlit as st
from pydantic import ValidationError
from api.main import CropRecord
from api_client import run_csv_pipeline_via_api

def render_eda_dashboard():
    st.markdown("""
    <div style="background:linear-gradient(135deg,#0F172A,#1E293B);padding:2rem;border-radius:16px;color:white;margin-bottom:2rem">
      <h1 style="color:white;margin:0">📊 ETL + Structured EDA</h1>
      <p style="color:#CBD5E1">FastAPI extraction · Pydantic validation · pandas cleaning · CSV load/reload</p>
    </div>""",unsafe_allow_html=True)
    st.caption("Source: database/crop_recommendation.csv committed to GitHub. PlantVillage image processing remains separate.")
    with st.expander("API endpoint, query parameters and Pydantic validation"):
        st.code("POST /api/pipeline/run?drop_duplicates=true&fill_numeric_missing=true&include_records=true")
        st.write("The API key is sent in the X-API-Key header. HTTP 200 means success; 401 means an invalid key; 422 means invalid input/data; 500 means a server-side pipeline error.")
        st.code('''class CropRecord(BaseModel):
    N: float = Field(ge=0)
    humidity: float = Field(ge=0, le=100)
    ph: float = Field(ge=0, le=14)
    label: str = Field(min_length=1)''',language="python")
        invalid={"N":80,"P":40,"K":30,"temperature":25,"humidity":70,"ph":15,"rainfall":120,"soil_texture":"Loam","label":"Rice"}
        try:
            CropRecord.model_validate(invalid)
            st.error("The invalid sample was unexpectedly accepted.")
        except ValidationError as exc:
            st.warning("Rejected sample: pH = 15. The constraint 0 ≤ pH ≤ 14 was violated.")
            st.code(str(exc).splitlines()[0])
    if st.button("🚀 Run Pipeline",type="primary",key="repository_csv_pipeline"):
        try:
            with st.spinner("Calling FastAPI, validating, cleaning, saving and reloading the CSV..."):
                df,meta=run_csv_pipeline_via_api()
            st.session_state["crop_pipeline_df"]=df
            st.session_state["crop_pipeline_metadata"]=meta
            st.success("API extraction and CSV ETL completed; saved CSV was reloaded successfully.")
        except Exception as exc: st.error(f"CSV pipeline failed: {exc}")
    df=st.session_state.get("crop_pipeline_df"); meta=st.session_state.get("crop_pipeline_metadata")
    if df is None: st.info("Click Run Pipeline to extract the committed CSV automatically."); return
    a,b,c,d=st.columns(4)
    a.metric("Source rows",f'{meta["raw_rows"]:,}')
    b.metric("Clean rows",f'{meta["clean_rows"]:,}')
    c.metric("Duplicates removed",f'{meta["duplicates_removed"]:,}')
    d.metric("Crop classes",len(meta["classes"]))
    st.caption(f'Saved to {meta["saved_csv"]} · index=False · reload verified: {meta["reload_verified"]}. Each run rereads the original CSV and overwrites the processed file instead of appending, so reruns do not accumulate duplicate rows.')
    st.dataframe(df.head(50),use_container_width=True)
    st.download_button("Download cleaned CSV",df.to_csv(index=False),"crop_recommendation_clean.csv","text/csv")
    st.subheader("Cleaning audit")
    st.write("Rows removed because target label was missing:",meta["rows_removed"]-meta["duplicates_removed"])
    st.dataframe(pd.DataFrame({"Missing after cleaning":df.isna().sum()}),use_container_width=True)
    st.subheader("Structured EDA")
    left,right=st.columns(2)
    with left:
        st.write("Crop class distribution")
        st.bar_chart(df["label"].value_counts().rename_axis("Crop").to_frame("Records"))
    with right:
        st.write("Numeric feature correlation")
        st.dataframe(df.select_dtypes(include="number").corr().round(2),use_container_width=True)
    st.write("Feature summary")
    st.dataframe(df.describe(include="all").transpose(),use_container_width=True)
    st.subheader("Ask a new EDA question")
    question=st.selectbox("Choose a question",[
        "Which crop has the most records?","What is the average temperature?",
        "Which numeric feature has the highest average?","What is the average pH for each crop?"
    ],key="eda_live_question")
    if question=="Which crop has the most records?":
        counts=df["label"].value_counts(); st.success(f"{counts.index[0]} has the most records ({int(counts.iloc[0])}).")
    elif question=="What is the average temperature?": st.success(f'Average temperature: {df["temperature"].mean():.2f} °C')
    elif question=="Which numeric feature has the highest average?":
        means=df.select_dtypes(include="number").mean().sort_values(ascending=False); st.success(f"{means.index[0]} has the largest numeric mean ({means.iloc[0]:.2f}).")
    else: st.dataframe(df.groupby("label")["ph"].mean().sort_values(ascending=False).rename("Average pH").to_frame(),use_container_width=True)
