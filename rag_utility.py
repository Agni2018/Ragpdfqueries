import os
from langchain_community.document_loaders import UnstructuredFileLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import ChatOllama
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_classic.chains import RetrievalQA
working_dir=os.path.dirname(os.path.abspath((__file__)))
embedding=HuggingFaceEmbeddings()
llm=ChatOllama(
  model='llama3.1',
  temperature=0.0
)
def data_ingestion(filename):
    loader=UnstructuredFileLoader(f"{working_dir}/{filename}")
    document=loader.load()
    text_splitter=RecursiveCharacterTextSplitter(
        chunk_size=2000,
        chunk_overlap=500
    )
    text_chunks=text_splitter.split_documents(document)
    vectordb=Chroma.from_documents(
        documents=text_chunks,
        embedding=embedding,
        persist_directory=f"{working_dir}/vector_store"
    )
    return 0
def answer_question(user_question):
    vectordb=Chroma(
        persist_directory=f"{working_dir}/vector_store",
        embedding_function=embedding
    )
    retriever=vectordb.as_retriever()
    qa_chain=RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever

    )
    response=qa_chain.invoke({"query": user_question})
    answer=response["result"]
    return answer

