import streamlit as st
import os
from langchain_groq import ChatGroq
from langchain_community.embeddings import OllamaEmbeddings
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate
from langchain.chains import create_retrieval_chain
from langchain_community.vectorstores import FAISS
from langchain_community.document_loaders import PyPDFDirectoryLoader


from dotenv import load_dotenv
load_dotenv()

## load the GROQ API KEY
groq_api_key = os.getenv("GROQ_API_KEY")

LLM = ChatGroq(groq_api_key = groq_api_key,model_name ="Llama3-8b-8192")

## prompt template
prompt = ChatPromptTemplate.from_template(
    '''
    Answer the questions based on the provided context only.
    please provide the most acurate response based on the question
    <context>
    {context}
    <context>
    Question:{input}

    '''
    
)

## creating vectorstore

def create_vector_embeddings():
    if "vectors" not in st.session_state:
        st.session_state.embeddings = OllamaEmbeddings(model='mxbai-embed-large')
        st.session_state.loader = PyPDFDirectoryLoader("research_papers")  # Data Ingestion step
        st.session_state.docs = st.session_state.loader.load()
        st.session_state.text_splitter= RecursiveCharacterTextSplitter(chunk_size = 1000,chunk_overlap = 50)
        st.session_state.final_documents =st.session_state.text_splitter.split_documents(st.session_state.docs)
        st.session_state.vector=FAISS.from_documents(st.session_state.final_documents,st.session_state.embeddings)

user_prompt = st.text_input("Enter the query from the research paper")

if st.button("Document Embedding"):
    create_vector_embeddings()
    st.write("Vector Database is ready")

import time

if user_prompt:
    document_chain = create_stuff_documents_chain(LLM,prompt)
    retriever = st.session_state.vector.as_retriever()
    retrieval_chain = create_retrieval_chain(retriever,document_chain)

    start = time.process_time()
    response = retrieval_chain.invoke({'input':user_prompt})
    print(f"Response time :{time.process_time()-start}")

    st.write(response['answer'])


    ## with a streamlit expander
    with st.expander('Document similarity Search'):
     for i,doc in enumerate(response['context']):
        st.write(doc.page_content)
        st.write('-------------------------')