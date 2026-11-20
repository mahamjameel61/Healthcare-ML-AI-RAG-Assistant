from dotenv import load_dotenv 
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()

embedding_model = HuggingFaceEmbeddings(model_name = 'sentence-transformers/all-MiniLM-L6-v2')
#load vectorestore
vectorstore = Chroma(
    persist_directory= "chroma_db",
    embedding_function=embedding_model
)

retriever = vectorstore.as_retriever(
    search_type = "mmr",
    search_kwargs = {
        "k":4,
        "fetch_k":10,
        "lambda_mult":0.5 #diverse results
    }   
)

llm_model = ChatGroq(model="openai/gpt-oss-120b")

prompt = ChatPromptTemplate.from_messages(
    [
        ("system",
        """You are an AI-powered Healthcare Knowledge Assistant.

Base your answers primarily on the provided context.

if the answer is not present in the provided context,
say: "I could not find the answer in the available knowledge base."

Your goal is to help users understand Machine Learning and Artificial Intelligence concepts, applications, and research in healthcare.
"""
        ),
        (
            "human",
            """Conetxt:
{context}

Question:
{question}
"""
        )

    ]
)

print("Rag System created ")
print("press 0 to exit ")

while True:
    query = input("You : ")
    if query == "0":
        break

    docs = retriever.invoke(query)
    context = "\n\n".join(
        [doc.page_content for doc in docs]
    )

    final_prompt= prompt.invoke({
        "context":context,
        "question": query
    })

    response = llm_model.invoke(final_prompt)

    print(f"\n AI: {response.content}")





