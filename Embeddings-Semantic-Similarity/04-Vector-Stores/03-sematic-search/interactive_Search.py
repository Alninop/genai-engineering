from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings


embedding_model = OllamaEmbeddings(
    model = "nomic-embed-text",
)


documents = [

    "Python is a popular programming language.",
    "Java is widely used for enterprise application development.",
    "Machine Learning allows computers to learn patterns from data",
    "Deep learning is a subset of machine learning that auses neural networks.",
    "The indian economy has grown significantly in recent years",
    "Aritficial intelligence is being used in many industries"
]

vector_store = Chroma(
    collection_name = "interactive_search_collection",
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

query = input("Enter your question: ")

retrieved_documents = retriever.invoke(query)


print("\n Query")
print(query)

print("\n Retrieved Documents")

for index, document in enumerate(retrieved_documents, start=1):
    print(f"{index}. {document.page_content}")