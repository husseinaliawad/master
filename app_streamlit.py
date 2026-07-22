import streamlit as st

from src.recommend import HybridRecommender


@st.cache_resource
def load_recommender() -> HybridRecommender:
    return HybridRecommender()


st.set_page_config(page_title="Job Recommender", layout="wide")

st.title("Metadata Job Recommender")
st.write("Search jobs using only metadata fields.")

query = st.text_input("Job title or query", value="")

k = st.slider("Top K results", min_value=5, max_value=20, value=10, step=1)
max_per_company = st.slider(
    "Max results per company", min_value=1, max_value=5, value=2, step=1
)
use_filters = st.checkbox("Use query filters", value=True)
use_rerank = st.checkbox("Use cross-encoder rerank", value=False)

if query.strip():
    recommender = load_recommender()
    results = recommender.recommend(
        query,
        k=k,
        max_per_company=max_per_company,
        use_filters=use_filters,
        use_rerank=use_rerank,
    )
    if results.empty:
        st.warning("No results found.")
    else:
        st.caption(f"Applied filters: {results['applied_filters'].iloc[0]}")
        st.dataframe(results, use_container_width=True)
else:
    st.info("Enter a query to get recommendations.")
