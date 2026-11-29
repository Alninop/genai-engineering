from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma


embedding_model = OllamaEmbeddings(
    model="nomic-embed-text"
)


documents = [
    "Python is a high-level, interpreted programming language known for its readable syntax and wide use in data science, web development, and automation.",
    "Java is an object-oriented, platform-independent language that compiles to bytecode and runs on the JVM, making it popular for enterprise and Android applications.",
    "AI is the field of building computer systems that can perform tasks normally requiring human intelligence, such as understanding language, recognizing images, reasoning, and solving problems",
    "Embeddings are numerical vector representations of text that capture meaning, so similar items are close together in vector space.",
    "Python is a programming language built around the idea that code should be easy to read and write. Created by Guido van Rossum and first released in 1991, it lets beginners get results quickly while still scaling up to serious work, from scripting small tasks to powering large applications at companies around the world.",
    "Java is a widely used, object-oriented programming language designed around the principle of write once, run anywhere, meaning code compiled for the Java Virtual Machine can run on any device that supports it"
]

metadata = [
    {
        "category": "programming",
        "language": "python"
    },
    {
        "category": "programming",
        "language": "java"
    },
    {
        "category": "artificial_intelligence",
        "language": "python"
    },
    {
        "category": "artificial_intelligence",
        "language": "python"
    },
    {
        "category": "programming",
        "language": "python"
    },
    {
        "category": "programming",
        "language": "java"
    }
]

vector_store = Chroma(
    collection_name="metadata_filtering_demo",
    embedding_function=embedding_model
)

vector_store.add_texts(
    texts=documents,
    metadatas=metadata
)


print("\n=============== Documents STORED ==================== ")
print(
    "Total Documents: ",
    vector_store._collection.count()
)

query = input("Enter your question: ")

print("============================ Searching WITHOUT filter ======================")

results = vector_store.similarity_search(query, k=3)


for index, document in enumerate(results, start = 1):

    print(f"\n----- Result {index} -----")
    print("Content: ")
    print(document.page_content)

    print("Metadata: ")
    print(document.metadata)



print("============================ Searching WITH filter ======================")

filtered_results = vector_store.similarity_search(
    query,
    k=3,
    filter={
        "language": "python"
    }
)

for index, document in enumerate(filtered_results, start=1):
    print(f"\n----- Result {index} -----")
    print("Content: ")
    print(document.page_content)

    print("Metadata: ")
    print(document.metadata)