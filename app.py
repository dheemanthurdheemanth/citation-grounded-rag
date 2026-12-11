import streamlit as st
from rag import process_pdf, search

st.title("Citation-Grounded RAG System")

uploaded_file = st.file_uploader(
    "Upload your PDF",
    type=["pdf"]
)

if uploaded_file:
    count = process_pdf(uploaded_file)
    st.success(f"PDF processed! {count} chunks created.")

question = st.text_input("Ask a question")

if st.button("Ask"):
    results = search(question)

    if results:
        st.subheader("Retrieved Answers")

        for item in results:
            st.write(item["text"])
            st.caption(f"Source: Page {item['page']}")
    else:
        st.warning("Not found in document")