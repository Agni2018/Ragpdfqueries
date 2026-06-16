import os
import streamlit as st
from rag_utility import data_ingestion,answer_question
st.set_page_config(
    page_title="RAG_PAGE",
    page_icon="📚",
    layout="centered"
)
st.title("RAG Question Answering")
working_dir=os.path.dirname(os.path.abspath((__file__)))
uploaded_file=st.file_uploader("Upload a pdf file",type=["pdf"])
if uploaded_file is not None:
    save_path=os.path.join(working_dir,uploaded_file.name)
    with open(save_path,"wb") as f:
        f.write(uploaded_file.getbuffer())
    processed_document=data_ingestion(uploaded_file.name)
    st.info("Document processed successfully")
user_question=st.text_area("Ask anything about this document")
if(st.button("Answer")):
    answer=answer_question(user_question)
    st.markdown("Your answer")
    st.markdown(answer)


