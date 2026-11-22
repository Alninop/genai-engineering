import chromadb
import ollama

client = chromadb.Client()


collection = client.get_or_create_collection(name = "python_collection")


documents = [

    "Python is a popular programming language.",
    "Java is widely used for enterprise application development.",
    "Machine Learning allows computers to learn patterns from data",
    "The indian economy has grown significantly in recent years"
]


response = ollama.embed(
    model = "nomic-embed-text",
    input = documents,
)


embeddings = response["embeddings"]

collection.add(

    ids=[
        "doc_001",
        "doc_002",
        "doc_003",
        "doc_004"
    ],
    documents = documents,
    embeddings = embeddings,
    metadatas=[
        {"category": "programming"},
        {"category": "programming"},
        {"category": "artificial-intelligence"},
        {"category": "geopolitics"},
    ]
)

print("Documents added successfully")
print("Number of documents: ", collection.count())




# Similarity Search

query = "What programming language are commontly used?"

query_embedding = ollama.embed(
    model = "nomic-embed-text",
    input = query,
)["embeddings"][0]

results = collection.query(
    query_embeddings=[query_embedding],
    n_results=2,
)


print("\n Query")
print(query)

print("\n Search Results")

for document in results["documents"][0]:
    print("-", document)