from langchain_community.document_loaders import PyPDFLoader

loader = PyPDFLoader("/Users/sahilchhabra/Documents/sample_stock_market.pdf")

documents = loader.load()

print("Number of documents:", len(documents))

for index, document in enumerate(documents, start=1):
    print(f"\n---- Document {index} ----")

    print("Content: ")
    print(document.page_content[:300])
    print("\nMetadata: ")
    print(document.metadata)
