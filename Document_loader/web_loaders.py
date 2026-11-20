from langchain_community.document_loaders import WebBaseLoader
url = "https://alaqsa.com.pk/product-category/buy-best-price-used-laptops-in-lahore-pakistan/hp-1/"
data = WebBaseLoader(url)
docs = data.load()
print(len(docs))
print(docs[0].page_content)

"""
its working now you can connect this data to llms
"""