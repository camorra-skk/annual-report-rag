"""Streamlit app: upload an annual report PDF, ask questions and get answers with source pages (final Week 9 version)."""

import streamlit as st
import os
import tempfile
os.environ["TOKENIZERS_PARALLELISM"] = "false"

from mon_pdf_extraction import ingest, ask

# 1. Page title and description
st.title("RAG Pipeline UI")
st.write("UI to ask Query for Infosys Annual Report")

# 2. Load collection once into session_state
#    Hint: if "collection" not in st.session_state: ...
#    Show a spinner while loading: with st.spinner("Loading PDF..."):

uploaded_file = st.file_uploader("Upload a PDF", type="pdf")


if uploaded_file:
    if "last_file" not in st.session_state or st.session_state.last_file != uploaded_file.name:
        st.session_state.pop("collection", None)
        st.session_state.pop("result", None)
        st.session_state.last_file = uploaded_file.name

if uploaded_file and "collection" not in st.session_state:
    if uploaded_file.size > 50 * 1024 * 1024:  # 50MB limit
        st.error("PDF too large — please upload a file under 50MB.")
    else:
        with st.spinner(f"Ingesting {uploaded_file.name}..."):
            # save uploaded file to a temp path first
            
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                tmp.write(uploaded_file.read())
                tmp_path = tmp.name

            st.session_state.collection = ingest(tmp_path, uploaded_file.name)
            if st.session_state.collection.count() == 0:
                st.error("Could not extract text from this PDF — try another file.")
                st.session_state.pop("collection", None)
            else:
                st.success(f"Loaded {uploaded_file.name} — {st.session_state.collection.count()} chunks indexed")

if "collection" in st.session_state:
    if st.button("Clear / Upload new PDF"):
        st.session_state.pop("collection", None)
        st.session_state.pop("result", None)
        st.session_state.pop("last_file", None)
        st.rerun()
# 3. Text input for the question
query = st.text_input("Enter your query?")

# 4. Button — when clicked:
#    - Show a spinner while asking
#    - Call ask(query, st.session_state.collection, min_score=0.1)
#    - Store result in st.session_state too (so it persists after rerun)

if st.button("Ask"):
    if "collection" not in st.session_state:
        st.warning("Please upload a PDF first.")
    elif not query:
        st.warning("Please enter a question.")
    else:
        with st.spinner("Thinking..."):
            try:
                st.session_state.result = ask(query, st.session_state.collection, min_score=0.1)
            except Exception as e:
                st.error(f"Something went wrong: {e}")

# 5. If there's a result in session_state, display it:
#    - st.markdown(result["answer"])
#    - st.expander for sources

if "result" in st.session_state:
    result = st.session_state.result
    
    # show the answer
    st.markdown(result["answer"])
    
    # show sources in a collapsible expander
    with st.expander(f"Sources — {len(result['sources'])} chunks used"):
        for i, chunk in enumerate(result["sources"], start=1):
            st.markdown(f"**Page {chunk['page']}** — Source {i}")
            st.write(chunk['text'][:100] + "...")
            st.divider()