import os
import gradio as gr
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

PERSIST_DIR = "chroma_db"
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
LLM_MODEL_NAME = "openai/gpt-oss-120b"

# Initialize embedding model and LLM once at startup
embedding_model = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL_NAME)
llm_model = ChatGroq(model=LLM_MODEL_NAME)

splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200,
)

prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """You are an AI-powered Healthcare Knowledge Assistant.

Base your answers primarily on the provided context.

If the answer is not present in the provided context,
say: "I could not find the answer in the available knowledge base."

Your goal is to help users understand Machine Learning and Artificial Intelligence concepts, applications, and research in healthcare.""",
        ),
        (
            "human",
            """Recent Chat History:
{chat_history}

Context:
{context}

Question:
{question}""",
        ),
    ]
)


def load_vectorstore() -> Chroma | None:
    """Load existing Chroma DB if it already contains persisted files."""
    if os.path.exists(PERSIST_DIR) and os.listdir(PERSIST_DIR):
        return Chroma(
            persist_directory=PERSIST_DIR,
            embedding_function=embedding_model,
        )
    return None


vectorstore = load_vectorstore()


def get_retriever():
    if vectorstore is None:
        return None
    return vectorstore.as_retriever(
        search_type="mmr",
        search_kwargs={
            "k": 4,
            "fetch_k": 10,
            "lambda_mult": 0.5,
        },
    )


def ingest_pdfs(files):
    """Load uploaded PDFs, split into chunks, and persist into Chroma."""
    global vectorstore

    if not files:
        return "Please upload at least one PDF file first."

    file_list = files if isinstance(files, list) else [files]
    all_chunks = []
    processed_names = []

    try:
        for file_path in file_list:
            # Gradio File with default filepath mode returns a path string
            path = file_path if isinstance(file_path, str) else file_path.name
            loader = PyPDFLoader(path)
            docs = loader.load()
            chunks = splitter.split_documents(docs)
            all_chunks.extend(chunks)
            processed_names.append(os.path.basename(path))

        if not all_chunks:
            return "No text could be extracted from the uploaded PDF(s)."

        if vectorstore is None:
            vectorstore = Chroma.from_documents(
                documents=all_chunks,
                embedding=embedding_model,
                persist_directory=PERSIST_DIR,
            )
        else:
            vectorstore.add_documents(all_chunks)

        return (
            f"Indexed **{len(all_chunks)} chunks** from: "
            f"{', '.join(processed_names)}."
        )
    except Exception as exc:
        return f"Error indexing PDFs: {exc}"


def format_history(history) -> str:
    """Convert Gradio Chatbot messages into readable history text."""
    if not history:
        return "None"

    lines = []
    # Keep last 6 messages to stay concise
    for msg in history[-6:]:
        if isinstance(msg, dict):
            role = msg.get("role", "user").capitalize()
            content = msg.get("content", "")
            if isinstance(content, list):
                content = " ".join(
                    part.get("text", "") if isinstance(part, dict) else str(part)
                    for part in content
                )
            lines.append(f"{role}: {content}")
        elif isinstance(msg, (list, tuple)) and len(msg) == 2:
            if msg[0]:
                lines.append(f"User: {msg[0]}")
            if msg[1]:
                lines.append(f"Assistant: {msg[1]}")
    return "\n".join(lines) if lines else "None"


def answer_question(message: str, history: list, show_sources: bool):
    """Retrieve relevant chunks via MMR and generate a grounded response."""
    if not message or not message.strip():
        return "Please enter a question."

    retriever = get_retriever()
    if retriever is None:
        return (
            "No knowledge base found yet. Upload a PDF/book on the left and click "
            "**Process & Index PDFs** first."
        )

    docs = retriever.invoke(message)
    if not docs:
        return "I could not find the answer in the available knowledge base."

    context = "\n\n".join(doc.page_content for doc in docs)
    formatted_history = format_history(history)

    final_prompt = prompt.invoke(
        {
            "chat_history": formatted_history,
            "context": context,
            "question": message,
        }
    )

    response = llm_model.invoke(final_prompt)
    answer_text = response.content

    if show_sources:
        source_notes = []
        for idx, doc in enumerate(docs, start=1):
            src = os.path.basename(doc.metadata.get("source", "Unknown PDF"))
            page = doc.metadata.get("page")
            page_label = f"Page {page + 1}" if isinstance(page, int) else "Page N/A"
            preview = " ".join(doc.page_content.split())[:180]
            source_notes.append(f"- **[{idx}] {src} ({page_label}):** {preview}...")
        answer_text += "\n\n---\n**Retrieved Context:**\n" + "\n".join(source_notes)

    return answer_text


with gr.Blocks(title="Healthcare ML & AI RAG Assistant") as demo:
    gr.Markdown("# Healthcare ML & AI RAG Assistant")
    gr.Markdown(
        "Upload PDFs or books to index them into Chroma, then ask questions grounded in your documents."
    )

    with gr.Row():
        with gr.Column(scale=1):
            file_upload = gr.File(
                label="Upload PDF / Book",
                file_types=[".pdf"],
                file_count="multiple",
                type="filepath",
            )
            index_btn = gr.Button("Process & Index PDFs", variant="primary")
            status_box = gr.Markdown(
                "Status: Ready."
                + (
                    f" Existing database detected in `{PERSIST_DIR}`."
                    if vectorstore is not None
                    else " Upload a PDF to create the database."
                )
            )
            show_sources_toggle = gr.Checkbox(
                label="Show retrieved chunk previews",
                value=True,
            )

        with gr.Column(scale=2):
            gr.ChatInterface(
                fn=lambda message, history, show_src: answer_question(
                    message, history, show_src
                ),
                additional_inputs=[show_sources_toggle],
                examples=[
                    ["How is machine learning applied in clinical diagnosis?"],
                    ["What challenges exist with healthcare datasets?"],
                ],
            )

    index_btn.click(
        fn=ingest_pdfs,
        inputs=[file_upload],
        outputs=[status_box],
    )


if __name__ == "__main__":
    demo.launch(share=True)
    
