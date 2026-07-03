# 🤖 PDF Assistant (RAG Pipeline)

A lightweight, fast, and local Retrieval-Augmented Generation (RAG) application built to chat with PDF documents. This project implements a modern LCEL (LangChain Expression Language) architecture, utilizing local embeddings for privacy and Groq's API for ultra-fast LLM inference.

## ⚙️ Tech Stack

* **Frontend:** Streamlit (Custom CSS UI)
* **Orchestration:** LangChain (LCEL Architecture)
* **LLM:** Llama-3.3-70b-versatile (via Groq API)
* **Embeddings:** HuggingFace (`all-MiniLM-L6-v2`)
* **Vector Database:** FAISS (Local)

## ✨ Features

* **Local Document Processing:** Document vectors are generated and stored locally using FAISS, ensuring local data handling.
* **High-Speed Inference:** Powered by Groq's inference engine for near-instant, low-latency responses.
* **Context-Aware Architecture:** The system is strictly prompted to formulate answers based *only* on the provided PDF context, effectively mitigating hallucinations.
* **Production-Ready UI:** Custom CSS is injected to hide default Streamlit watermarks, providing a clean, SaaS-like chat interface.

## 🚀 Quick Start (Local Development)

### 1. Clone the repository
```bash
git clone [https://github.com/YourUsername/RAG-Assistant-Bot.git](https://github.com/YourUsername/RAG-Assistant-Bot.git)
cd RAG-Assistant-Bot