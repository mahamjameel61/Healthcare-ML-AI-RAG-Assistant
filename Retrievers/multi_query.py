from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_classic.retrievers.multi_query import MultiQueryRetriever
from langchain_groq import ChatGroq
from dotenv import load_dotenv

load_dotenv()

docs = [
    Document(page_content="Gradient descent is an optimization algorithm used in machine learning."),
    Document(page_content="Gradient descent minimizes the loss function."),
    Document(page_content="Gradient descent is an optimization that minimizes the loss function."),
    Document(page_content="Neural networks use gradient descent for training."),
    Document(page_content="Support Vector Machines are supervised learning algorithms.")
]

embeddings = HuggingFaceEmbeddings(model_name = 'sentence-transformers/all-MiniLM-L6-v2')
vectorstore = Chroma.from_documents(docs, embeddings)
retriever = vectorstore.as_retriever()

llm_model = ChatGroq(model="openai/gpt-oss-120b") 
multi_query_retriever = MultiQueryRetriever.from_llm(
    retriever=retriever,
    llm=llm_model
)

query = "What is gradient descent?" 
docs = multi_query_retriever.invoke(query) #multiple queries of this question will be generated with the help of llm, then multiquery retriever will retrieves the relevant but diverese results/docs.

print("\nRetrieved Documents:\n")

for doc in docs:
    print(doc.page_content)

##Results
"""
Retrieved Documents:

Gradient descent is an optimization algorithm used in machine learning.
Gradient descent is an optimization that minimizes the loss function.
Neural networks use gradient descent for training.
Gradient descent minimizes the loss function.
"""   