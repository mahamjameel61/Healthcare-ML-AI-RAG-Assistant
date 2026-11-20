from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document

docs = [
    Document(page_content = "Python is used for Artificial Intelligence.", metadata = {"source": "DataScience_book"}),
    Document(page_content = "Numpy is used for numerical analysis in Python.", metadata = {"source": "DataScience_book"}),
    Document(page_content = "Deep Learning is the sub_branch of Machine Learning.", metadata = {"source": "DL_book"})
]

embedding_model = HuggingFaceEmbeddings(model_name = 'sentence-transformers/all-MiniLM-L6-v2')

vectorstore = Chroma.from_documents(
    documents = docs,
    embedding = embedding_model,
    persist_directory= "chroma_db1" #a folder will be created that saves these embeddings init.
)

result = vectorstore.similarity_search("what is used for numerical analysis?", k=2) #k means top similar results.

for r in result:
    print(r.page_content)
    print(r.metadata)

retriver = vectorstore.as_retriever()
docs = retriver.invoke("what is Deep Learning?")
for d in docs:
    print(d.page_content)