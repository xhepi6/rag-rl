"""Streamlit frontend for the Rilindja RAG system."""

import os

import httpx
import streamlit as st

API_URL = os.environ.get("API_URL", "http://localhost:8000")

st.set_page_config(page_title="Arkivi i Rilindjes", page_icon="📰")
st.title("📰 Kërko në Arkivin e Rilindjes")
st.caption("Kërkim mbi arkivin e gazetës Rilindja (1945–1990)")

# Sidebar filters
with st.sidebar:
    st.header("Filtrat")
    year_from = st.number_input(
        "Viti nga", min_value=1945, max_value=1990, value=1945
    )
    year_to = st.number_input("Viti deri", min_value=1945, max_value=1990, value=1990)
    limit = st.slider("Rezultate", min_value=1, max_value=20, value=5)
    mode = st.selectbox("Mënyra e kërkimit", ["hybrid", "dense", "sparse"])

# Search form
query = st.text_input("Bëni një pyetje rreth arkivit", placeholder="p.sh. Tito")

if st.button("Kërko", type="primary") and query:
    with st.spinner("Duke kërkuar dhe gjeneruar përgjigjen..."):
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
            st.error(f"Nuk u lidh dot me API-n: {e}")
            st.stop()
        except httpx.HTTPStatusError as e:
            st.error(f"Gabim nga API: {e.response.status_code} — {e.response.text[:200]}")
            st.stop()

    st.session_state["last_result"] = data

# Display results
if "last_result" in st.session_state:
    data = st.session_state["last_result"]

    st.subheader("Përgjigja")
    st.markdown(data["answer"])

    st.subheader("Burimet")
    for i, src in enumerate(data["sources"], 1):
        with st.expander(
            f"[{i}] {src['date']} — faqja {src['page']} (pikët: {src['score']:.3f})"
        ):
            st.markdown(src["text_excerpt"])
