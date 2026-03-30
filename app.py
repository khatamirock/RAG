import streamlit as st
from query import ask_question

st.set_page_config(page_title="Simple RAG App", layout="wide")

st.title("📄 ASK QUESTIONS... ")

question = st.text_input(
    "Ask something about your uploaded documents:"
)

if question:
    with st.spinner("Searching documents..."):
        answer, sources, results= ask_question(question)

    st.subheader("Answer")
    st.write(answer)

    st.subheader("Sources")
    for src in sources:
        st.write(f"- {src}")

    st.subheader("Retrieved Documents")
    for doc in results:
        st.write(f"- {doc.metadata.get('source', 'unknown')}")
        st.write(doc.page_content)
        st.write("---")