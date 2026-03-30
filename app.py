import streamlit as st
import os
from langchain_groq import ChatGroq
from langchain_community.document_loaders import WebBaseLoader
from langchain_community.embeddings import OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_community.vectorstores import FAISS
import time
from dotenv import load_dotenv

load_dotenv()

groq_api_key = os.environ['GROQ_API_KEY']
llm = ChatGroq(groq_api_key=groq_api_key, model_name="llama-3.3-70b-versatile")


if "vectors" not in st.session_state:
    st.session_state.embeddings = OllamaEmbeddings(model="nomic-embed-text")
    st.session_state.loader = WebBaseLoader("https://docs.smith.langchain.com/")
    st.session_state.docs = st.session_state.loader.load()
    
    st.session_state.text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    st.session_state.final_documents = st.session_state.text_splitter.split_documents(st.session_state.docs)
    st.session_state.vectors = FAISS.from_documents(st.session_state.final_documents, st.session_state.embeddings)

st.title("ChatGroq Search")

# Modern LangChain 1.2.13 approach
prompt_template = ChatPromptTemplate.from_template(
    """
    Answer the questions based on the provided context only.
    Please provide the most accurate response based on the question
    
    Context: {context}
    
    Question: {question}
    
    Answer:
    """
)

def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

retriever = st.session_state.vectors.as_retriever()

# Create the chain using LCEL (LangChain Expression Language)
rag_chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | prompt_template
    | llm
    | StrOutputParser()
)

prompt = st.text_input("Input your prompt here")

if prompt:
    start = time.process_time()
    response = rag_chain.invoke(prompt)
    print("Response time: ", time.process_time() - start)
    st.write(response)
    
    # Show retrieved documents
    with st.expander("Document Similarity Search"):
        docs = retriever.invoke(prompt)
        for i, doc in enumerate(docs):
            st.write(doc.page_content)
            st.write("--------------------------------")