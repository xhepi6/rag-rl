"""Streamlit frontend for the Rilindja RAG system."""

import os

import httpx
import streamlit as st

API_URL = os.environ.get("API_URL", "http://localhost:8000")
MODES = {"hybrid": "Hibrid (kuptim + fjalë)", "dense": "Sipas kuptimit", "keyword": "Fjalë të sakta"}
ERRORS = {
    429: "Shumë pyetje për momentin. Provoni përsëri pas pak.",
    503: "Kërkimi nuk është konfiguruar ende.",
}


def forwarded_headers() -> dict:
    # The API rate-limits per client; pass on the address Caddy saw.
    xff = st.context.headers.get("X-Forwarded-For")
    return {"X-Forwarded-For": xff} if xff else {}


st.set_page_config(page_title="Arkivi i Rilindjes", page_icon="📰")
st.title("📰 Kërko në Arkivin e Rilindjes")
st.caption("Kërkim mbi arkivin e gazetës Rilindja (1945–1990)")

with st.sidebar:
    st.header("Filtrat")
    year_from = st.number_input("Viti nga", min_value=1945, max_value=1990, value=1945)
    year_to = st.number_input("Viti deri", min_value=1945, max_value=1990, value=1990)
    limit = st.slider("Burime", min_value=1, max_value=20, value=5)
    mode = st.selectbox("Mënyra e kërkimit", list(MODES), format_func=MODES.get)

query = st.text_input("Bëni një pyetje rreth arkivit", placeholder="p.sh. Kuvendi i Krahinës", max_chars=500)

if st.button("Kërko", type="primary") and query.strip():
    if year_from > year_to:
        st.error("“Viti nga” duhet të jetë para “Viti deri”.")
        st.stop()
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
                headers=forwarded_headers(),
                timeout=90.0,
            )
        except httpx.RequestError:
            st.error("Shërbimi nuk është i arritshëm për momentin.")
            st.stop()
    if resp.status_code != 200:
        st.error(ERRORS.get(resp.status_code, f"Gabim nga shërbimi ({resp.status_code})."))
        st.stop()
    st.session_state["last_result"] = resp.json()

if "last_result" in st.session_state:
    data = st.session_state["last_result"]

    st.subheader("Përgjigja")
    st.markdown(data["answer"])

    st.subheader("Burimet")
    for src in data["sources"]:
        # Rank only: RRF and cosine scores mean nothing to readers (#7).
        with st.expander(f"[{src['rank']}] {src['date']} — faqja {src['page']}"):
            st.markdown(src["text_excerpt"])
            url = src.get("page_image_url")
            if url:
                # The browser loads the scan straight from S3 through a short-lived signed URL.
                st.image(url)
                st.markdown(f"[Hap faqen e plotë]({url})")
