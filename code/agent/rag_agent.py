import streamlit as st
from langchain_core.tools import tool
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

from tools.retriever import retrieve_unified
from tools.generator import get_chat_model

@tool
def sanskrit_retriever(query: str) -> str:
    """Retrieves relevant Sanskrit document chunks."""
    context, _ = retrieve_unified(query)
    return context

def answer_sanskrit_query(query: str, top_k: int = 3):
    """
    Performs a standard RAG flow: Retrieval followed by Generation.
    """
    # Step A: Retrieve context and sources
    context, sources = retrieve_unified(query, top_k=top_k)

    # Step B: Generation using a clean RAG prompt
    chat_model = get_chat_model()
    
    rag_prompt = ChatPromptTemplate.from_template("""
You are an expert in Sanskrit literature and Ayurveda.
Use the provided context to answer the user's question accurately.

Context:
{context}

Question:
{question}

Rules:
1. Use ONLY the provided context. Do NOT use outside knowledge.
2. If the answer is not in the context, say: "Not available in context."
3. Respond in the same language as the user (English, Hindi, or Sanskrit).
4. Be clear, concise, and respectful.

Answer:""")

    # Standard chain pattern
    chain = (
        {"context": lambda x: context, "question": RunnablePassthrough()}
        | rag_prompt
        | chat_model
        | StrOutputParser()
    )

    response = chain.invoke(query)
    return response, sources