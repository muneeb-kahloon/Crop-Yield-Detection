import os
from typing import Any

import pandas as pd
import requests
import streamlit as st

def run_csv_pipeline_via_api() -> tuple[pd.DataFrame, dict[str, Any]]:
    """Fetch and clean the repository CSV through the protected FastAPI service."""
    base_url = str(st.secrets.get("FASTAPI_URL", os.getenv("FASTAPI_URL", ""))).strip().rstrip("/")
    api_key = str(st.secrets.get("FASTAPI_API_KEY", os.getenv("FASTAPI_API_KEY", ""))).strip()
    if not base_url:
        raise RuntimeError("FASTAPI_URL is missing. Deploy api/main.py and set FASTAPI_URL in .env / Streamlit Secrets.")
    if not api_key:
        raise RuntimeError("FASTAPI_API_KEY is missing. Set it in .env / Streamlit Secrets.")
    response = requests.post(
        f"{base_url}/pipeline/run",
        headers={"X-API-Key": api_key},
        timeout=90,
    )
    response.raise_for_status()
    payload = response.json()
    if payload.get("status") != "success":
        raise RuntimeError(payload.get("detail", "FastAPI pipeline returned an unexpected response."))
    return pd.DataFrame(payload["records"]), {k: v for k, v in payload.items() if k != "records"}
