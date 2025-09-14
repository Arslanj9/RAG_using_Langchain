# 📖 RAG Application with Google Gemini & FAISS

This project demonstrates a Retrieval-Augmented Generation (RAG) pipeline using LangChain, Google Gemini models, and FAISS for vector search.

It allows you to:

Split documents into chunks 📝

Generate embeddings using Google’s text-embedding-004 🔎

Store and retrieve vectors using FAISS 🗂️

Answer user queries using Google Gemini (gemini-1.5-flash / gemini-1.5-pro) 🤖

# ⚡ Features

✅ Pure Google AI integration (no Hugging Face, no PyTorch)

✅ Uses FAISS for efficient vector similarity search

✅ RAG pipeline built on LangChain

✅ Easily extendable for PDFs, text files, or web data

# 🛠️ Installation

Clone the repo and set up a Python environment:

git clone https://github.com/Arslanj9/RAG_using_Langchain/tree/main
cd RAG_using_Langchain

# Create virtual environment
python -m venv venv
source venv/bin/activate   # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt


requirements.txt (minimal):

langchain
langchain-google-genai
langchain-community
faiss-cpu
python-dotenv

# 🔑 Setup API Key

Go to Google AI Studio
.

Generate a new API key.

Create a .env file in your project root:

GOOGLE_API_KEY=your_api_key_here

# 🚀 Usage

Run the RAG app:

python app.py


# Example interaction:

Q: What is RAG in LangChain?
A: RAG (Retrieval-Augmented Generation) combines external knowledge with LLMs by retrieving relevant context and passing it to the model.

# 📂 Project Structure
rag-gemini/
│-- app.py              # Main RAG application
│-- requirements.txt    # Dependencies
│-- .env                # Google API Key
│-- README.md           # Project documentation

# 🔮 Roadmap

 Add PDF ingestion with PyPDFLoader

 Add web scraping for knowledge base

 Build a simple Streamlit UI for chat

# 🤝 Contributing

Contributions are welcome! Feel free to fork this repo, open issues, or submit pull requests.
