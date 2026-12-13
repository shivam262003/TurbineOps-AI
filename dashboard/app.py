"""Streamlit operator console for the TurbineOps FastAPI service."""

import os

import pandas as pd
import requests
import streamlit as st

from turbineops.config import FEATURE_INFO, SENSOR_FEATURES, TARGET_INFO

API_URL = os.getenv("API_URL", "http://localhost:8000").rstrip("/")

st.set_page_config(page_title="TurbineOps AI", page_icon="⚙️", layout="wide")
st.title("⚙️ TurbineOps AI")
st.caption("Industrial intelligence demo · Historical UCI gas-turbine data · Not connected to real equipment")


def api_get(path):
    response = requests.get(f"{API_URL}{path}", timeout=10)
    response.raise_for_status()
    return response.json()


def api_post(path, payload):
    response = requests.post(f"{API_URL}{path}", json=payload, timeout=45)
    response.raise_for_status()
    return response.json()


try:
    health = api_get("/health")
except requests.RequestException as exc:
    st.error(f"Cannot reach the API at {API_URL}. Start the API first. Details: {exc}")
    st.stop()

if health["status"] != "ready":
    st.warning("Models are not trained. Run `python scripts/download_data.py` and `python scripts/train.py`.")
    st.stop()

try:
    metadata = api_get("/api/v1/metadata")
except requests.RequestException as exc:
    st.error(f"Could not load model metadata: {exc}")
    st.stop()

with st.sidebar:
    st.subheader("System status")
    st.success("API connected")
    st.caption(f"Model version: {metadata['model_version']}")
    st.caption(f"Trained: {metadata['trained_at_utc'][:19]} UTC")
    st.info("Demo only. Do not use these estimates to operate or control an actual turbine.")

predict_tab, explain_tab, monitor_tab, assistant_tab, model_tab = st.tabs(
    ["Prediction lab", "Explainability", "Monitoring", "Knowledge assistant", "Model report"]
)

with predict_tab:
    st.subheader("Try a sensor reading")
    st.write("Change the values, then ask the trained models for estimates. Defaults are dataset reference averages.")
    columns = st.columns(4)
    sensor_values = {}
    for index, feature in enumerate(SENSOR_FEATURES):
        info = FEATURE_INFO[feature]
        with columns[index % 4]:
            sensor_values[feature] = st.number_input(
                f"{feature} · {info['label']} ({info['unit']})",
                value=float(info["default"]),
                format="%.3f",
                key=f"sensor_{feature}",
            )

    if st.button("Run AI analysis", type="primary"):
        try:
            result = api_post("/api/v1/predict", sensor_values)
            st.session_state["last_prediction"] = result
        except requests.RequestException as exc:
            st.error(f"Prediction failed: {exc}")

    result = st.session_state.get("last_prediction")
    if result:
        st.divider()
        st.subheader("Model estimates")
        cards = st.columns(3)
        for index, target in enumerate(["TEY", "CO", "NOX"]):
            item = result["predictions"][target]
            with cards[index]:
                st.metric(TARGET_INFO[target]["label"], f"{item['value']:.3f} {item['unit']}")
                interval = item["interval_90"]
                st.caption(f"Nominal 90% interval: {interval['lower']:.3f} – {interval['upper']:.3f}")
                if "high_emission_risk" in item:
                    risk = item["high_emission_risk"]
                    st.write(f"Dataset-relative high-emission probability: **{risk['probability']:.1%}**")
                    st.write("Flagged for review" if risk["flag"] else "Not flagged by this classifier")
        st.subheader("Sensor anomaly screening")
        if result["anomaly"]["is_unusual"]:
            st.warning(f"Unusual sensor combination detected. Score: {result['anomaly']['score']:.4f}")
        else:
            st.success(f"No anomaly flagged by this model. Score: {result['anomaly']['score']:.4f}")
        if result["input_warnings"]:
            for warning in result["input_warnings"]:
                st.warning(warning)
        with st.expander("Important limitations"):
            for note in result["limitations"]:
                st.write(f"- {note}")

with explain_tab:
    st.subheader("Why did the model produce this estimate?")
    target = st.selectbox("Prediction target", ["TEY", "CO", "NOX"])
    if st.button("Explain last sensor input"):
        last_result = st.session_state.get("last_prediction")
        last_inputs = st.session_state.get("last_inputs")
        if last_inputs is None:
            # Use the current sensor controls if the user has not saved a prediction yet.
            last_inputs = {feature: st.session_state.get(f"sensor_{feature}", FEATURE_INFO[feature]["default"]) for feature in SENSOR_FEATURES}
        try:
            explanation = api_post("/api/v1/explain", last_inputs | {"target": target})
            st.session_state["last_explanation"] = explanation
        except requests.RequestException as exc:
            st.error(f"Explanation request failed: {exc}")
    explanation = st.session_state.get("last_explanation")
    if explanation:
        st.metric("Prediction at current inputs", f"{explanation['prediction_at_current_inputs']:.3f}")
        st.caption(explanation["method"] + " · Not a causal explanation")
        impact_frame = pd.DataFrame(explanation["feature_sensitivities"])
        impact_frame = impact_frame.rename(columns={
            "feature": "Sensor",
            "prediction_change_when_reset_to_median": "Prediction change when reset to median",
        })
        st.dataframe(impact_frame[["Sensor", "Prediction change when reset to median"]], use_container_width=True, hide_index=True)
        st.warning(explanation["warning"])
        st.write("Global permutation importance")
        importance = pd.DataFrame(explanation["global_permutation_importance"])
        st.bar_chart(importance.set_index("feature")["importance"])
        if st.button("Run optional SHAP explanation"):
            last_inputs = st.session_state.get("last_inputs") or {
                feature: st.session_state.get(f"sensor_{feature}", FEATURE_INFO[feature]["default"])
                for feature in SENSOR_FEATURES
            }
            try:
                shap_result = api_post("/api/v1/explain/shap", last_inputs | {"target": target})
                st.session_state["last_shap_explanation"] = shap_result
            except requests.HTTPError as exc:
                st.warning(f"SHAP is not available or the request failed: {exc}")
            except requests.RequestException as exc:
                st.error(f"SHAP request failed: {exc}")
        shap_result = st.session_state.get("last_shap_explanation")
        if shap_result:
            st.write("SHAP feature attributions")
            shap_frame = pd.DataFrame(shap_result["feature_attributions"])
            st.bar_chart(shap_frame.set_index("feature")["shap_value"])
            st.caption(shap_result["warning"])

with monitor_tab:
    st.subheader("Model and data monitoring")
    st.write("Upload a CSV with at least 30 rows and the eight sensor columns to compare it with the training distribution.")
    upload = st.file_uploader("Sensor batch CSV", type=["csv"])
    if upload is not None:
        frame = pd.read_csv(upload)
        missing = [feature for feature in SENSOR_FEATURES if feature not in frame.columns]
        if missing:
            st.error(f"CSV is missing columns: {missing}")
        elif len(frame) < 30:
            st.warning("Please provide at least 30 rows for a more stable drift comparison.")
        elif st.button("Check data drift"):
            readings = frame[SENSOR_FEATURES].replace({float("nan"): None}).to_dict(orient="records")
            try:
                drift = api_post("/api/v1/monitoring/drift", {"readings": readings})
                drift_frame = pd.DataFrame.from_dict(drift["features"], orient="index").reset_index(names="sensor")
                st.dataframe(drift_frame, use_container_width=True, hide_index=True)
                st.metric("Maximum feature PSI", drift["maximum_feature_psi"])
                st.caption(drift["note"])
            except requests.RequestException as exc:
                st.error(f"Drift check failed: {exc}")

with assistant_tab:
    st.subheader("Turbine knowledge assistant")
    st.write("Searches the project's curated notes. Optional local Ollama generation can be enabled with environment variables.")
    question = st.text_area("Ask about sensors, validation, model limits or anomaly detection", height=90)
    if st.button("Ask knowledge base"):
        if len(question.strip()) < 5:
            st.warning("Enter a slightly more detailed question.")
        else:
            try:
                answer = api_post("/api/v1/assistant/ask", {"question": question})
                st.session_state["assistant_answer"] = answer
            except requests.RequestException as exc:
                st.error(f"Assistant request failed: {exc}")
    answer = st.session_state.get("assistant_answer")
    if answer:
        st.caption(f"Mode: {answer['mode']}")
        st.markdown(answer["answer"])
        if answer.get("sources"):
            st.write("Sources:", ", ".join(source["file"] for source in answer["sources"]))

with model_tab:
    st.subheader("Evaluation report")
    st.write("The following scores are computed by the training script on the locked 2015 test period.")
    for target, values in metadata["metrics"].items():
        with st.expander(f"{target} · {values['selected_model']}", expanded=True):
            score_columns = st.columns(4)
            score_columns[0].metric("MAE", f"{values['mae']:.4f}")
            score_columns[1].metric("RMSE", f"{values['rmse']:.4f}")
            score_columns[2].metric("R²", f"{values['r2']:.4f}")
            score_columns[3].metric("90% interval coverage", f"{values['interval_coverage']:.1%}")
            st.json(values.get("high_emission_risk", {"note": "Not applicable to this target."}))
    st.subheader("Evaluation split")
    st.json(metadata["data_summary"])
    st.caption("The exact timestamps are not provided by UCI; year and within-year row order are used.")

# Remember the current reading when a prediction has run so the explainability tab can reuse it.
if st.session_state.get("last_prediction"):
    st.session_state["last_inputs"] = {
        feature: st.session_state.get(f"sensor_{feature}", FEATURE_INFO[feature]["default"])
        for feature in SENSOR_FEATURES
    }
