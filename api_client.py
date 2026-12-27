"""HTTP client for the FastAPI endpoint mounted on this Streamlit app."""
import os
from urllib.parse import urlparse
import pandas as pd
import requests
import streamlit as st

def _setting(name: str) -> str:
    value = os.getenv(name, "")
    try:
        value = value or st.secrets.get(name, "")
    except Exception:
        pass
    return str(value).strip()

def run_csv_pipeline_via_api():
    base_url = _setting("FASTAPI_URL").rstrip("/")
    api_key = _setting("FASTAPI_API_KEY")
    if not base_url:
        raise ValueError("FASTAPI_URL is missing. Set it to this Streamlit app's public HTTPS URL.")
    if not api_key:
        raise ValueError("FASTAPI_API_KEY is missing from Streamlit Secrets.")
    parsed = urlparse(base_url)
    if parsed.scheme != "https" and parsed.hostname not in {"localhost", "127.0.0.1"}:
        raise ValueError("FASTAPI_URL must use HTTPS.")
    endpoint = f"{base_url}/api/pipeline/run"
    response = requests.post(
        endpoint,
        params={"drop_duplicates": "true", "fill_numeric_missing": "true", "include_records": "true"},
        headers={"X-API-Key": api_key},
        timeout=(10, 120),
    )
    if not response.ok:
        try:
            detail = response.json().get("detail", response.text)
        except ValueError:
            detail = response.text
        raise RuntimeError(f"FastAPI returned HTTP {response.status_code}: {detail}")
    payload = response.json()
    records = payload.pop("records", None)
    if not isinstance(records, list) or not records:
        raise ValueError("FastAPI returned no cleaned CSV records.")
    return pd.DataFrame.from_records(records), payload
