#load pdf
#split into chunks
#create embeddingd to vectorestore
# store embeddings in chorma (vectorestore)

from langchain_community.document_loaders import PyPDFLoader 
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma


#load pdf into docs
pdf_data =  PyPDFLoader("Document_loader\Machine Learning and AI for Healthcare.pdf") 
docs = pdf_data.load()

#splitting & chunking
splitter = RecursiveCharacterTextSplitter(
    chunk_size = 1000,
    chunk_overlap = 200
)
chunks = splitter.split_documents(docs)

#embeddings & vectorstore
embedding_model = HuggingFaceEmbeddings(model_name = 'sentence-transformers/all-MiniLM-L6-v2')

vectorstore = Chroma.from_documents(
    documents= chunks,
    embedding= embedding_model,
    persist_directory= "chroma_db" #a folder will be created that saves these embeddings init.
)


