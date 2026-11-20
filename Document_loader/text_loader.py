from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import CharacterTextSplitter

#character based splitting on txt data
splitter = CharacterTextSplitter(
    separator= "",
    chunk_size = 1000,
    chunk_overlap = 1
)

data = TextLoader("Document_loader\ML_notes.txt")
# print(data) #object
docs = data.load()
chunks = splitter.split_documents(docs)

print(len(chunks))
for i in chunks:
    print(i.page_content)
    print()
    print()
    print()