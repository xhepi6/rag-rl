"""Streamlit frontend for the Rilindja RAG system."""

import os

import httpx
import streamlit as st

API_URL = os.environ.get("API_URL", "http://localhost:8000")

st.set_page_config(page_title="Rilindja Archive", page_icon="📰")
st.title("📰 Rilindja Archive Search")
st.caption("RAG over the Rilindja newspaper archive (1945–1990)")

# Sidebar filters
with st.sidebar:
    st.header("Filters")
    year_from = st.number_input(
        "Year from", min_value=1945, max_value=1990, value=1945
    )
    year_to = st.number_input("Year to", min_value=1945, max_value=1990, value=1990)
    limit = st.slider("Results", min_value=1, max_value=20, value=5)
    mode = st.selectbox("Search mode", ["hybrid", "dense", "sparse"])

# Search form
query = st.text_input("Ask a question about the archive", placeholder="e.g. Tito")

if st.button("Search", type="primary") and query:
    with st.spinner("Searching and generating answer..."):
        try:
            resp = httpx.post(
                f"{API_URL}/search",
                json={
                    "query": query,
                    "year_from": year_from if year_from > 1945 else None,
                    "year_to": year_to if year_to < 1990 else None,
                    "limit": limit,
                    "mode": mode,
                },
                timeout=90.0,
            )
            resp.raise_for_status()
            data = resp.json()
        except httpx.RequestError as e:
            st.error(f"Could not connect to API: {e}")
            st.stop()
        except httpx.HTTPStatusError as e:
            st.error(f"API error: {e.response.status_code} — {e.response.text[:200]}")
            st.stop()

    st.session_state["last_result"] = data

# Display results
if "last_result" in st.session_state:
    data = st.session_state["last_result"]

    st.subheader("Answer")
    st.markdown(data["answer"])

    st.subheader("Sources")
    for i, src in enumerate(data["sources"], 1):
        with st.expander(
            f"[{i}] {src['date']} — page {src['page']} (score: {src['score']:.3f})"
        ):
            st.text(src["text_excerpt"])
