"""Streamlit UI and FastAPI REST endpoints served by one Streamlit deployment."""
import os
import streamlit as st
from starlette.routing import Mount

try:
    secret_key = str(st.secrets.get("FASTAPI_API_KEY", "")).strip()
    if secret_key:
        os.environ["FASTAPI_API_KEY"] = secret_key
except Exception:
    pass

from api.main import app as fastapi_app

app = st.App(
    "dashboard.py",
    routes=[Mount("/api", app=fastapi_app)],
)
