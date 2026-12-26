
# RAG-Based Medical Assistant 🏥

A Retrieval-Augmented Generation (RAG) medical chatbot built using Python, LangChain, OpenAI, Pinecone and FastAPI.

The application retrieves relevant information from a medical reference PDF and uses a Large Language Model (LLM) to generate context-based answers to users' medical questions.

> **Disclaimer:** This project is developed for educational and medical information purposes only. It is not a medical diagnostic tool and does not replace consultation with qualified healthcare professionals.

## 🚀 Project Overview

The Medical Assistant uses RAG (Retrieval-Augmented Generation) to provide answers based on information stored in a medical reference book.

Instead of relying only on the LLM's pre-trained knowledge, the system retrieves relevant document sections from Pinecone and provides them as context to the LLM before generating an answer.

### Key Features

- PDF document loading and text extraction.
- Text chunking using Recursive Character Text Splitter.
- Text embeddings using OpenAI Embeddings.
- Vector storage and similarity search using Pinecone.
- Retrieval-Augmented Generation using LangChain.
- Context-aware question answering.
- Conversation history using ConversationBufferMemory.
- FastAPI backend.
- Interactive web interface using HTML, CSS and JavaScript.

## 🛠️ Technology Stack

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| FastAPI | Backend framework |
| LangChain | RAG pipeline and LLM integration |
| OpenAI GPT | Answer generation |
| OpenAI Embeddings | Text vectorization |
| Pinecone | Vector database |
| PyPDFLoader | PDF document loading |
| Jinja2 | HTML template rendering |
| HTML, CSS, JavaScript | Frontend interface |

## 🧠 How It Works

The application follows a Retrieval-Augmented Generation workflow.

```text
             Medical PDF
                  |
                  v
            Document Loader
                  |
                  v
             Text Splitter
                  |
                  v
              Text Chunks
                  |
                  v
          OpenAI Embeddings
                  |
                  v
           Pinecone Database
                  |
                  |
           User Question
                  |
                  v
              Retriever
                  |
                  v
         Relevant Documents
                  |
                  v
       Prompt + Retrieved Context
                  +
           Chat History
                  |
                  v
              OpenAI GPT
                  |
                  v
           Generated Answer
                  |
                  v
            Chat Interface
```

## 📁 Project Structure

```text
RAG-Based-Medical-Assistant/
│
├── app.py
├── store_index.py
├── requirements.txt
├── README.md
├── .env
├── .env.example
├── .gitignore
│
├── src/
│   ├── helper.py
│   └── prompt.py
│
├── data/
│   └── Medical_book.pdf
│
├── templates/
│   └── chat.html
│
├── static/
│   └── style.css
│
└── research/
    └── trials.ipynb
```

**Folder descriptions:**

- `app.py` – Main FastAPI application and chatbot routes.
- `store_index.py` – Loads documents, creates embeddings and stores them in Pinecone.
- `src/helper.py` – Contains reusable helper functions.
- `src/prompt.py` – Contains the system prompt and prompt templates.
- `data/` – Stores the medical reference PDF.
- `templates/` – Contains the HTML chat interface.
- `static/` – Contains CSS and other frontend assets.
- `research/` – Contains experiments and testing notebooks.
- `.env` – Stores API keys and environment variables.
- `.env.example` – Provides an example of required environment variables.
- `.gitignore` – Specifies files Git should ignore.

## ⚙️ Installation and Setup

### 1. Clone the Repository

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd RAG-Based-Medical-Assistant
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate the environment on Windows:

```bash
.venv\Scripts\activate
```

### 3. Install Dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If FastAPI dependencies are not already included:

```bash
pip install "fastapi[standard]" python-multipart jinja2
```

### 4. Configure Environment Variables

Create a `.env` file in the project root.

Add your API credentials:

```env
OPENAI_API_KEY=your_openai_api_key
PINECONE_API_KEY=your_pinecone_api_key
PINECONE_INDEX_NAME=your_index_name
```

**Important:** Never upload your actual `.env` file or API keys to GitHub.

Use `.env.example` to share the required variable names without exposing credentials.

### 5. Prepare the Medical PDF

Place your medical reference PDF inside the `data/` directory.

Example:

```text
data/
└── Medical_book.pdf
```

The application uses PyPDFLoader and DirectoryLoader to load PDF documents.

### 6. Create and Populate the Pinecone Index

The project uses OpenAI's embedding model:

```python
embeddings = OpenAIEmbeddings(
    model="text-embedding-3-small",
    dimensions=512
)
```

The Pinecone index must use the same embedding dimension.

Run the indexing script:

```bash
python store_index.py
```

This process:

1. Loads the medical PDF.
2. Splits the document into smaller chunks.
3. Generates embeddings for the chunks.
4. Stores the vectors and metadata in Pinecone.

### 7. Run the FastAPI Application

Start the application using:

```bash
uvicorn app:app --reload
```

Open your browser:

```text
http://127.0.0.1:8000
```

You can now interact with the Medical Assistant through the web interface.

## 🔍 Important RAG Concepts

### 1. Document Loading

PDF documents are loaded using `PyPDFLoader` and `DirectoryLoader`.

```python
loader = DirectoryLoader(
    path="data/",
    glob="*.pdf",
    loader_cls=PyPDFLoader
)

documents = loader.load()
```

### 2. Text Splitting

Documents are divided into smaller chunks using `RecursiveCharacterTextSplitter`.

```python
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)

text_chunks = text_splitter.split_documents(documents)
```

- **Chunk Size:** Approximate maximum size of each text chunk, measured in characters here.
- **Chunk Overlap:** Repeated text between neighbouring chunks to preserve context.

### 3. Embeddings

Embeddings convert text into numerical vectors that represent semantic meaning.

The project uses OpenAI's `text-embedding-3-small` model with 512 dimensions.

### 4. Vector Database

Pinecone stores the generated embeddings and enables semantic similarity search.

### 5. Retrieval

The retriever searches Pinecone and returns the most relevant document chunks.

```python
retriever = docsearch.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 3}
)
```

Here, `k=3` means the retriever returns three matching chunks.

### 6. RAG Chain

LangChain combines document retrieval and answer generation.

```python
question_answer_chain = create_stuff_documents_chain(
    model,
    prompt
)

rag_chain = create_retrieval_chain(
    retriever,
    question_answer_chain
)
```

The chain retrieves relevant information and passes it to the LLM as context.

### 7. Conversation Memory

The chatbot uses `ConversationBufferMemory` to store previous user questions and AI responses.

`MessagesPlaceholder` inserts the conversation history into the prompt, allowing the chatbot to understand follow-up questions.

```python
memory = ConversationBufferMemory(
    memory_key="chat_history",
    return_messages=True
)
```

## 🔐 Security

- API keys are stored in `.env`.
- `.env` is excluded using `.gitignore`.
- `.env.example` contains placeholder credentials.
- Never commit API keys, passwords or private credentials.
- Each developer should configure their own API credentials.

## 🛠️ Troubleshooting

**Pinecone HTTP 413 Error**

The request payload is too large. Reduce the upload batch size and inspect chunk and metadata sizes.

**ModuleNotFoundError**

Activate the correct virtual environment and install the project dependencies.

**Pinecone API Key TypeError**

Use the correct imports:

```python
from pinecone import Pinecone
from langchain_pinecone import PineconeVectorStore
```

**CSS Not Loading**

Check that the static folder is mounted correctly in FastAPI:

```python
app.mount(
    "/static",
    StaticFiles(directory="static"),
    name="static"
)
```

## 📌 Future Improvements

- Implement session-based conversation memory.
- Improve retrieval accuracy using hybrid search.
- Experiment with BM25 and reranking.
- Add better document filtering and metadata handling.
- Implement user authentication.
- Add automated evaluation of RAG responses.
- Improve error handling and production deployment.

## ⚠️ Disclaimer

This chatbot is an educational project designed to demonstrate Retrieval-Augmented Generation and conversational AI.

Its responses may be incomplete or inaccurate. It should not be used for self-diagnosis, treatment decisions or emergencies. Always consult a qualified healthcare professional for medical advice.

## 👨‍💻 Author

Developed as a hands-on project to explore:

- Generative AI
- Retrieval-Augmented Generation (RAG)
- LangChain
- Vector Databases
- OpenAI Models
- FastAPI
- Conversational AI
```

**Before publishing:** Replace `<YOUR_GITHUB_REPOSITORY_URL>` with your actual repository URL, verify that the folder names match your project, and make sure the medical PDF is legally shareable before committing it.
