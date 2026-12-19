## 🏥 Healthcare ML & AI RAG Assistant

A **Retrieval-Augmented Generation (RAG)** system that answers questions about *Machine Learning and AI for Healthcare*. Instead of relying on an LLM's general knowledge, every answer is grounded in passages retrieved from the book, so responses stay relevant, traceable, and less prone to hallucination.

The book takes a practical, hands-on approach to big data, AI, and machine learning in healthcare. It covers theory and applications, evaluating model performance, the ethical implications of these tools, and closes with case studies from leading health organizations.

---
### ✨ Features

- **End-to-end RAG pipeline** built with LangChain: loader → splitter → embeddings → vector store → retriever → LLM
- **Persistent vector database** (Chroma), so the book is indexed once and reused on every run
- **MMR retrieval** (Maximal Marginal Relevance) for relevant *and* diverse context chunks
- **Grounded answers**: the model is instructed to answer from the retrieved context, and to say so when the answer isn't in the knowledge base
- **Two interfaces**: a terminal chat (`main.py`) and a Gradio web app (`app.py`)
- **Web app extras**: upload and index new PDFs from the browser, conversation memory (last 6 messages), and optional retrieved-chunk previews with source and page number
- **Fast inference** through Groq

---
### 📸 Screenshots

#### Home screen
<img width="600" height="350" alt="Screenshot 2026-12-19 170951" src="https://github.com/user-attachments/assets/d1137689-92f3-4335-9bf0-656a04825023" />

#### Question and grounded answer
<img width="600" height="350" alt="Screenshot 2026-12-19 163728" src="https://github.com/user-attachments/assets/1ce1522c-e3fc-45bc-889a-bb24d0929b27" />

#### Retrieved source previews
<img width="600" height="350" alt="Screenshot 2026-12-19 163750" src="https://github.com/user-attachments/assets/6e95df7b-5e79-4d85-b383-7b9272dcb3d5" />

----
### 🧠 RAG Pipeline

```mermaid
flowchart LR
    A[📄 PDF Book] --> B[Document Loader<br/>PyPDFLoader]
    B --> C[Text Splitter<br/>RecursiveCharacterTextSplitter]
    C --> D[Embeddings<br/>all-MiniLM-L6-v2]
    D --> E[(Vector Database<br/>Chroma)]
    F[❓ User Question] --> G[Retriever<br/>MMR, k=4]
    E --> G
    G --> H[Prompt Template<br/>context + question]
    H --> I[LLM<br/>openai/gpt-oss-120b on Groq]
    I --> J[💬 Grounded Answer]
```

The pipeline has two phases.

#### Phase 1: Indexing (run once)

| Stage | Component | Details |
|---|---|---|
| **1. Document Loader** | `PyPDFLoader` | Reads the PDF page by page and keeps source and page metadata |
| **2. Chunking** | `RecursiveCharacterTextSplitter` | `chunk_size=1000`, `chunk_overlap=200`. Overlap preserves context across chunk boundaries |
| **3. Embeddings** | `sentence-transformers/all-MiniLM-L6-v2` (via `langchain-huggingface`) | Converts each chunk into a dense vector that captures its meaning |
| **4. Vector Database** | `Chroma` | Stores vectors and metadata, persisted to the local `chroma_db/` folder |

#### Phase 2: Querying (every question)

| Stage | Component | Details |
|---|---|---|
| **5. Retriever** | Chroma `as_retriever` with **MMR** | `k=4`, `fetch_k=10`, `lambda_mult=0.5`. Fetches 10 candidates, then picks the 4 that best balance relevance and diversity |
| **6. Prompt** | `ChatPromptTemplate` | Injects the retrieved context (and recent chat history in the web app) plus the user's question |
| **7. LLM** | `ChatGroq` → `openai/gpt-oss-120b` | Generates the final answer from the provided context |

#### Why MMR?

Plain similarity search often returns several near-duplicate chunks. MMR first retrieves a larger candidate pool (`fetch_k=10`) and then selects the final `k=4` chunks that are relevant to the query but different from each other. `lambda_mult=0.5` balances relevance and diversity equally.

#### Hallucination guardrail

The system prompt tells the model to base its answers primarily on the supplied context. If the answer isn't there, it replies:

> *"I could not find the answer in the available knowledge base."*

---
### 💻 Usage

#### Gradio Web app 
#### Quick demo: https://344cb2a2c81b8454f7.gradio.live
1. Upload one or more PDFs and click **Process & Index PDFs**. If `chroma_db/` already exists, it is loaded automatically.
2. Ask a question in the chat.
3. Toggle **Show retrieved chunk previews** to see exactly which passages (with source and page number) the answer was based on.
   
#### Example questions
- *How is machine learning applied in clinical diagnosis?*
- *What challenges exist with healthcare datasets?*
- *How should the performance of a healthcare ML model be evaluated?*
- *What are the ethical implications of using AI in healthcare?*
- *What can we learn from the case studies in the book?*

---
### 🛠️ Tech Stack

| Layer | Technology |
|---|---|
| Orchestration | [LangChain](https://www.langchain.com/) |
| Document loading | `PyPDFLoader` (`langchain-community`) |
| Text splitting | `langchain-text-splitters` |
| Embeddings | Hugging Face `all-MiniLM-L6-v2` |
| Vector store | [ChromaDB](https://www.trychroma.com/) |
| LLM | `openai/gpt-oss-120b` via [Groq](https://groq.com/) |
| Web UI | [Gradio](https://www.gradio.app/) |
| Config | `python-dotenv` |

---
### 📁 Project Structure

```text
Healthcare AI RAG Assistant/
├── .gitignore                                       # API keys (never commit this)
├── Document_loader/
│   └── Machine Learning and AI for Healthcare.pdf   # source book
├── createdb.py                                      # ingestion: load → split → embed → store
├── chroma_db/                                       # persisted vector database (auto-generated)
├── main.py                                          # command-line chat interface
├── app.py                                           # Gradio web interface
├── requirements.txt
└── README.md
```

| File | Purpose |
|---|---|
| `createdb.py` | Loads the PDF, splits it into chunks, embeds them, and saves them to Chroma |
| `main.py` | Loads the saved vector store and runs an interactive terminal Q&A loop |
| `app.py` | Gradio app with PDF upload and indexing, chat history, and retrieved-source previews |

---

### 📝 Notes
- **Re-indexing:** if you change the embedding model or chunking settings, delete `chroma_db/` and rebuild it. Mixing embeddings from different models gives poor retrieval.
- **Duplicate indexing:** uploading the same PDF twice in the web app adds its chunks again. Delete `chroma_db/` to start fresh.
- **Windows paths:** use forward slashes (`Document_loader/...pdf`) or a raw string in `createdb.py` to avoid escape-character issues.

---
### ⚠️ Disclaimer
This project is for **educational purposes only**. It is not a medical device and must not be used for clinical decision-making or as a substitute for professional medical advice.

---
### 🙏 Acknowledgements
- *Machine Learning and AI for Healthcare*, the knowledge source for this project
- [LangChain](https://www.langchain.com/), [ChromaDB](https://www.trychroma.com/), [Hugging Face](https://huggingface.co/), [Groq](https://groq.com/), and [Gradio](https://www.gradio.app/)
