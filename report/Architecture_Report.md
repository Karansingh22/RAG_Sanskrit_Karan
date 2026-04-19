# Technical Architecture Report: Sanskrit Intelligent RAG
**Project Name:** Sanskrit-RAG
**Date:** April 19, 2026
**Environment:** Local CPU Inference (no GPU required)

## 1. Executive Summary
This project implements a production-grade, modular Retrieval-Augmented Generation (RAG) pipeline specialized for Sanskrit literature. It solves the challenge of cross-lingual semantic search (English/Hindi queries matching Sanskrit sources) and runs strictly on consumer-grade hardware using CPU-only inference.

## 2. System Architecture
The system follows a decoupled, modular architecture adhering to modern LangChain 1.x standards and LangGraph-based agentic patterns.

### A. Data Ingestion & Preprocessing
*   **Multi-format Support:** Custom loaders for `.pdf`, `.txt`, and `.docx`.
*   **Sanskrit-Aware Chunking:** Uses `RecursiveCharacterTextSplitter` with specialized delimiters (`।`, `।।`) to maintain the semantic integrity of Sanskrit shlokas and prose.
*   **Deduplication:** An MD5-based hashing algorithm ensures that identical file contents are not indexed twice, optimizing storage and retrieval speed.

### B. Embedding & Retrieval Layer
*   **Multilingual Embeddings:** Utilizes the `paraphrase-multilingual-MiniLM-L12-v2` model. This allows the system to bridge the gap between user queries in English/Hindi and source documents in Sanskrit.
*   **Vector Engine:** `ChromaDB` (via `langchain-chroma`) provides persistent local storage and similarity search with relevance scoring.

### C. Large Language Model (LLM) Integration
*   **Model:** `Qwen/Qwen2.5-0.5B-Instruct`. This model is chosen for its superior performance-to-size ratio, enabling coherent reasoning on CPU with less than 8GB of RAM.
*   **Inference Strategy:** FP32 CPU inference using `transformers` and `torch`, wrapped in the `langchain-huggingface` `ChatHuggingFace` interface for compatibility with modern agents.

### D. Agentic Reasoning Layer
*   **LangChain 1.x `create_agent`**: Utilizes the latest unified agent API which runs on a simplified LangGraph runtime.
*   **Tool Binding:** The retriever is exposed as a structured tool, allowing the agent to decide when to search for information and when to rely on a conversational greeting.
*   **Safety Guardrails:** A customized topic filter prevents the agent from discussing off-topic subjects, ensuring strict alignment with Sanskrit literature and medicinal (Ayurveda) domains.

## 3. User Interface (UX)
*   **Framework:** Streamlit.
*   **Design Philosophy:** Minimalist "GPT-style" chat interface.
*   **Citations:** Automatically generates non-intrusive footnotes at the bottom of each answer, linking specific claims to page numbers and document names.

## 4. Performance Specifications
*   **Inference Time:** ~15–30 seconds for full RAG generation on standard CPU.
*   **RAM Footprint:** ~2–4 GB for full system operation.
*   **Similarity Logic:** Multilingual semantic overlap (Vectors).
