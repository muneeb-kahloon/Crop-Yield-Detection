import os
import json
import joblib
import pandas as pd
import streamlit as st

def render_sklearn_suitability():
    st.markdown("""
        <div style="background: linear-gradient(135deg, #065F46 0%, #059669 60%, #10B981 100%); padding: 2rem; border-radius: 16px; color: white; margin-bottom: 1.5rem;">
            <h1 style="color:white; margin:0; font-size:2.1rem; font-weight:800;">🌱 Smart Crop Suitability (scikit-learn ML Pipeline)</h1>
            <p style="color:#D1FAE5; margin-top:0.4rem; font-size:1.05rem;">End-to-end ColumnTransformer + RandomForest Pipeline tuned with 5-Fold GridSearchCV</p>
        </div>
    """, unsafe_allow_html=True)

    model_path = "models/crop_sklearn_pipeline.joblib"
    metrics_path = "database/sklearn_metrics.json"

    if not os.path.exists(model_path):
        st.error("Model file not found! Please run `python src/train_sklearn.py` first.")
        return

    model = joblib.load(model_path)

    # Interactive Input Form
    st.subheader("🧪 Enter Soil & Climate Parameters")
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        n_val = st.number_input("Nitrogen (N)", min_value=0.0, max_value=200.0, value=85.0)
        p_val = st.number_input("Phosphorus (P)", min_value=0.0, max_value=200.0, value=45.0)
    with col2:
        k_val = st.number_input("Potassium (K)", min_value=0.0, max_value=200.0, value=40.0)
        ph_val = st.slider("Soil pH", min_value=4.0, max_value=9.0, value=6.4, step=0.1)
    with col3:
        temp_val = st.number_input("Temperature (°C)", min_value=5.0, max_value=50.0, value=24.0)
        hum_val = st.number_input("Humidity (%)", min_value=10.0, max_value=100.0, value=72.0)
    with col4:
        rain_val = st.number_input("Rainfall (mm)", min_value=10.0, max_value=400.0, value=120.0)
        texture_val = st.selectbox("Soil Texture", ["Loam", "Sandy Loam", "Clay Loam", "Silt Loam"])

    if st.button("🚀 Predict Optimal Crop", use_container_width=True):
        input_df = pd.DataFrame([{
            "N": n_val,
            "P": p_val,
            "K": k_val,
            "temperature": temp_val,
            "humidity": hum_val,
            "ph": ph_val,
            "rainfall": rain_val,
            "soil_texture": texture_val
        }])

        pred_crop = model.predict(input_df)[0]
        probs = model.predict_proba(input_df)[0]
        prob_df = pd.DataFrame({
            "Crop": model.classes_,
            "Confidence (%)": [round(p * 100, 2) for p in probs]
        }).sort_values(by="Confidence (%)", ascending=False)

        st.success(f"✅ **Recommended Crop:** {pred_crop} ({prob_df.iloc[0]['Confidence (%)']}% confidence)")
        st.bar_chart(prob_df.set_index("Crop"))

    # Show Held-Out Test Set Evaluation Metrics
    if os.path.exists(metrics_path):
        st.markdown("---")
        st.subheader("📊 Held-Out Test Set Evaluation & GridSearchCV Summary")
        with open(metrics_path, "r") as f:
            metrics = json.load(f)

        m1, m2, m3 = st.columns(3)
        m1.metric("5-Fold CV Weighted F1", f"{metrics['cv_f1_score']}%")
        m2.metric("Held-Out Test Accuracy", f"{metrics['held_out_accuracy']}%")
        m3.metric("Held-Out Test F1-Score", f"{metrics['held_out_f1']}%")

        st.write("**Best Hyperparameters Found:**", metrics["best_params"])
        cm_df = pd.DataFrame(
            metrics["confusion_matrix"],
            index=[f"Actual: {c}" for c in metrics["classes"]],
            columns=[f"Pred: {c}" for c in metrics["classes"]]
        )
        st.write("**Held-Out Confusion Matrix:**")
        st.dataframe(cm_df, use_container_width=True)