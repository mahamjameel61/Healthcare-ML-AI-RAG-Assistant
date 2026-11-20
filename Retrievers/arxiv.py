from langchain_community.retrievers import ArxivRetriever

retriever = ArxivRetriever(
    load_max_docs=3,  #fetch 3 top similar docs
    load_all_available_meta=True
)

#query arxiv
docs = retriever.invoke("deep learning neural networks")

#print results
for i, doc in enumerate(docs):
    print(f"\nResult {i+1}")
    print("Title:", doc.metadata.get("Title"))
    print("Authors:", doc.metadata.get("Authors"))
    print("Summary:", doc.page_content[:500]) # print first 500 characters