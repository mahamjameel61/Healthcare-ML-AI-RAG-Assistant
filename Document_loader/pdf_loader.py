from langchain_community.document_loaders import PyPDFLoader
# from langchain_text_splitters import TokenTextSplitter
#-----------------Token based splitting by tokentextsplitter---------------------
# data = PyPDFLoader("Document_loader\AI-for-agricultural-advancement.pdf")

# docs = data.load()
# splitter = TokenTextSplitter(
#     chunk_size = 1000,
#     chunk_overlap = 10
# )
# chunks = splitter.split_documents(docs)
# #print(docs)
# print(len(chunks))
# print(chunks[0].page_content)

#---------RecursiveCharacterTextSplitter----------------
from langchain_text_splitters import RecursiveCharacterTextSplitter
data = PyPDFLoader("Document_loader\AI-for-agricultural-advancement.pdf")

docs = data.load()
splitter = RecursiveCharacterTextSplitter(
    chunk_size = 1000,
    chunk_overlap = 10
)
chunks = splitter.split_documents(docs)
#print(docs)
print(len(chunks))
print(chunks[0].page_content)