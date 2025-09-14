import os
from dotenv import load_dotenv

from langchain_google_genai import GoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain.docstore.document import Document
from langchain.text_splitter import CharacterTextSplitter
from langchain.chains import RetrievalQA
from langchain_core.prompts import PromptTemplate

# Load API key
load_dotenv()
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

# Step 1: Documents
text = """
LangChain is a framework for building applications with LLMs.
Retrieval Augmented Generation (RAG) combines external knowledge with LLMs.
It works by retrieving relevant context from a knowledge base and passing it to the model.
"""
docs = [Document(page_content=text)]

# Step 2: Split into chunks
splitter = CharacterTextSplitter(chunk_size=200, chunk_overlap=20)
chunks = splitter.split_documents(docs)

# Step 3: Google Embeddings
embeddings = GoogleGenerativeAIEmbeddings(model="text-embedding-004")

# Step 4: Store embeddings in FAISS
vectorstore = FAISS.from_documents(chunks, embeddings)
retriever = vectorstore.as_retriever()

# Step 5: Google Gemini LLM (use latest model)
llm = GoogleGenerativeAI(model="gemini-1.5-flash")

# Step 6: Prompt
prompt = PromptTemplate(
    template="Answer the question based on the context:\n\nContext: {context}\n\nQuestion: {question}\nAnswer:",
    input_variables=["context", "question"],
)

# Step 7: Retrieval QA Chain
qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    retriever=retriever,
    chain_type="stuff",
    chain_type_kwargs={"prompt": prompt},
)

# Step 8: Ask Question
query = "What is RAG in LangChain and what is Langchain?"
response = qa_chain.invoke({"query": query})  # <-- invoke instead of run

print("Q:", query)
print("A:", response)
