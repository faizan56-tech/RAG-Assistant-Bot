import streamlit as st
import os
from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

# 1. Environment variables load karein
load_dotenv()

# App ki basic setting
st.set_page_config(page_title="PDF Assistant Bot", page_icon="🤖")
st.title("🤖 Intelligent PDF Assistant")

# --- CUSTOM CSS FOR PROFESSIONAL LOOK ---
hide_st_style = """
            <style>
            #MainMenu {visibility: hidden;}
            footer {visibility: hidden;}
            header {visibility: hidden;}
            /* Chat bubbles ko thoda modern look dena */
            .stChatMessage {border-radius: 10px; padding: 10px; margin-bottom: 10px;}
            </style>
            """
st.markdown(hide_st_style, unsafe_allow_html=True)
# -----------------------------------------

# @st.cache_resource database ko memory mein save rakhega taake app fast chale
@st.cache_resource
def load_rag_pipeline():
    # Embeddings aur Database
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    vector_store = FAISS.load_local("faiss_index", embeddings, allow_dangerous_deserialization=True)
    retriever = vector_store.as_retriever(search_kwargs={"k": 3})
    
    # LLM
    llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0.3)
    
    # Prompt Template
    template = """You are an intelligent assistant. Use the following pieces of retrieved context to answer the user's question. If the answer is not in the context, just say 'I don't know based on the provided document'. Do not guess or make up information.

Context:
{context}

Question: {input}
"""
    prompt = ChatPromptTemplate.from_template(template)
    
    # Helper Function
    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)
        
    # Modern LCEL Chain
    rag_chain = (
        {"context": retriever | format_docs, "input": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )
    return rag_chain

# System ko background mein initialize karein
rag_chain = load_rag_pipeline()

# Chat history ko maintain rakhne ka logic
if "messages" not in st.session_state:
    st.session_state.messages = []

# Pehle ke messages screen par dikhayein
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# User ka input box
if user_input := st.chat_input("Apni PDF se mutaliq sawal puchiye..."):
    # User message show karein
    st.chat_message("user").markdown(user_input)
    st.session_state.messages.append({"role": "user", "content": user_input})

    # Bot ka loading spinner
    with st.spinner("Jawab dhoond raha hoon..."):
        try:
            # RAG Engine se jawab mangwayein
            response = rag_chain.invoke(user_input)
            
            # Bot ka jawab show karein
            with st.chat_message("assistant"):
                st.markdown(response)
            st.session_state.messages.append({"role": "assistant", "content": response})
            
        except Exception as e:
            st.error(f"Error aaya: {e}")