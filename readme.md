# 🔍 RAG Web Search Assistant (LangChain + Groq + FAISS)

## 📌 Overview

This project is a Retrieval-Augmented Generation (RAG) based AI assistant that answers user queries using real-time web content. It fetches data from a website, processes it into embeddings, and retrieves the most relevant context to generate accurate answers using a powerful LLM.

## 🚀 Features

* 🌐 Web content ingestion using LangChain WebBaseLoader
* 🧠 RAG pipeline (retrieval + generation)
* ⚡ Fast inference using Groq (LLaMA3)
* 🗂️ Vector database using FAISS
* 🔎 Semantic search with embeddings (Ollama)
* 🖥️ Interactive UI with Streamlit
* 📊 Displays retrieved document chunks for transparency

## 🛠️ Tech Stack

* Python
* LangChain
* Groq (LLaMA3)
* FAISS
* Ollama Embeddings
* Streamlit

## 📂 Project Structure

```bash
rag-web-search-assistant/
│
├── app.py
├── requirements.txt
├── .env.example
├── screenshots/
└── README.md
```

## ⚙️ Setup Instructions

### 1. Clone the repository

```bash
git clone https://github.com/AyushGup11/rag-web-search-assistant.git
cd rag-web-search-assistant
```

### 2. Create virtual environment

```bash
python -m venv venv
venv\Scripts\activate   # Windows
# source venv/bin/activate  # Mac/Linux
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Setup environment variables

Create a `.env` file:

```env
GROQ_API_KEY=your_api_key_here
```

### 5. Run the application

```bash
streamlit run app.py
```

---

## 🧠 How It Works

1. Loads web content using LangChain WebBaseLoader
2. Splits text into chunks using RecursiveCharacterTextSplitter
3. Converts text into embeddings using Ollama
4. Stores embeddings in FAISS vector database
5. Retrieves relevant chunks based on user query
6. Sends context + query to Groq LLM for response generation

---

## 🔗 Example Workflow

**User Input:**
"What is LangSmith?"

**System Flow:**

* Retrieves relevant web content
* Passes context to LLM
* Generates accurate answer

---

## 📸 Demo

(Add screenshots here)

### 🖥️ UI
![UI](./Screenshots/UI.png)

### ⚡ Output
![Output](./Screenshots/Output.png)

---

## 🌐 Use Cases

* AI-powered search engine
* Documentation assistant
* Knowledge base chatbot
* Research assistant

---

## 🔮 Future Improvements

* Add multi-URL input support
* Add chat history (memory)
* Deploy on cloud (Render / Streamlit Cloud)
* Add streaming responses
* Support multiple documents

---

## 👨‍💻 Author

Ayush Gupta
