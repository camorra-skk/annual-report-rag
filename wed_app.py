"""Week 9 Wed: first Streamlit UI for the RAG pipeline: type a question about the Infosys annual report."""

import streamlit as st
import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"

st.write("App loaded")  # ← add temporarily at the top

from mon_pdf_extraction import ingest, ask, PDF_PATH, COLLECTION_NAME

# 1. Page title and description
st.title("RAG Pipeline UI")
st.write("UI to ask Query for Infosys Annual Report")

# 2. Load collection once into session_state
#    Hint: if "collection" not in st.session_state: ...
#    Show a spinner while loading: with st.spinner("Loading PDF..."):

if "collection" not in st.session_state:
    with st.spinner("Loading PDF..."):
        st.session_state.collection = ingest(PDF_PATH, COLLECTION_NAME)

# 3. Text input for the question
query = st.text_input("Enter your query?")

# 4. Button — when clicked:
#    - Show a spinner while asking
#    - Call ask(query, st.session_state.collection, min_score=0.1)
#    - Store result in st.session_state too (so it persists after rerun)

if st.button("Ask"):
    with st.spinner("Thinking..."):
        st.session_state.result = ask(query, st.session_state.collection, min_score=0.1)  # what goes here?

# 5. If there's a result in session_state, display it:
#    - st.markdown(result["answer"])
#    - st.expander for sources

if "result" in st.session_state:
    result = st.session_state.result
    
    # show the answer
    st.markdown(result["answer"])
    
    # show sources in a collapsible expander
    with st.expander("Details"):
        for i, chunk in enumerate(result["sources"], start=1):
            st.markdown(f"**Page {chunk['page']}** — Source {i}")
            st.write(chunk['text'][:100] + "...")
            st.divider()