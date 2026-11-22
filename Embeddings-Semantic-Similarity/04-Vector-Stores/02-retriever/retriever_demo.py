from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings


embedding_model = OllamaEmbeddings(
    model = "nomic-embed-text",
)


documents = [

    "Python is a popular programming language.",
    "Java is widely used for enterprise application development.",
    "Machine Learning allows computers to learn patterns from data",
    "The indian economy has grown significantly in recent years"
]

vector_store = Chroma(
    collection_name = "python_documents",
    embedding_function=embedding_model,
)

vector_store.add_texts(
    texts = documents,
)

retriever = vector_store.as_retriever(
    search_kwargs = {
        "k": 2
    }
)

query = "What programming language are commontly used?"

retrieved_documents = retriever.invoke(query)


print("\n Query")
print(query)

print("\n Retrieved Documents")

for document in retrieved_documents:
    print("-", document.page_content)