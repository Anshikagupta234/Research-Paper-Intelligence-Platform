import streamlit as st
import pandas as pd
import config
from knowledge_base import KnowledgeBase
from retrieval import HybridRetriever
from analysis import Analyzer

st.set_page_config(page_title="Research Paper Intelligence", layout="wide")


@st.cache_resource
def load():
    kb = KnowledgeBase()
    r = HybridRetriever(kb)
    return kb, r, Analyzer(r)


kb, retriever, analyzer = load()
st.title("📚 Research Paper Intelligence Platform")

# ---------- Sidebar: upload & select ----------
with st.sidebar:
    st.header("Upload papers")
    files = st.file_uploader("PDFs", type="pdf", accept_multiple_files=True)
    if files and st.button("Index uploaded papers"):
        for f in files:
            path = config.PDF_DIR / f.name
            path.write_bytes(f.getbuffer())
            with st.spinner(f"Indexing {f.name}..."):
                st.write(f.name, "→", kb.ingest_pdf(path)["status"])
        retriever.invalidate()

    papers = kb.papers()
    st.header("Library")
    options = {f"{v['title'][:55]} ({k})": k for k, v in papers.items()}
    chosen = st.multiselect("Papers to analyze", list(options), default=list(options))
    ids = [options[c] for c in chosen]
    to_del = st.selectbox("Delete a paper", [""] + list(options))
    if to_del and st.button("Delete"):
        kb.delete_paper(options[to_del]); retriever.invalidate(); st.rerun()


def show(result):
    answer, sources = result
    st.markdown(answer)
    with st.expander("📎 Retrieved sources (page-level)"):
        st.dataframe(pd.DataFrame(sources), use_container_width=True)


if not ids:
    st.info("Upload and index at least one paper to begin.")
    st.stop()

t1, t2, t3, t4 = st.tabs(["💬 Ask", "⚖️ Compare", "🕳️ Gaps & Limitations", "📝 Literature Review"])
with t1:
    q = st.text_input("Ask a question across the selected papers")
    if q:
        with st.spinner("Searching & reasoning..."):
            show(analyzer.ask(q, ids))
with t2:
    if len(ids) < 2:
        st.warning("Select 2+ papers.")
    elif st.button("Compare methodologies & results"):
        with st.spinner("Comparing..."):
            show(analyzer.compare(ids))
with t3:
    if st.button("Identify gaps & limitations"):
        with st.spinner("Analyzing..."):
            show(analyzer.gaps(ids))
with t4:
    topic = st.text_input("Review topic (optional)")
    if st.button("Generate literature review"):
        with st.spinner("Writing..."):
            show(analyzer.literature_review(ids, topic))
