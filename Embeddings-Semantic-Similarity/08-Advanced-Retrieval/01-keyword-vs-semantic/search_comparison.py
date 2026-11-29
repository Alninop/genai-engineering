import ollama
from sklearn.metrics.pairwise import cosine_similarity



documents = [
    "Python is a high-level, interpreted programming language known for its readable syntax and wide use in data science, web development, and automation.",
    "Java is an object-oriented, platform-independent language that compiles to bytecode and runs on the JVM, making it popular for enterprise and Android applications.",
    "Retrieval-Augmented Generation (RAG) is a technique where a language model retrieves relevant documents from an external source and uses them as context to generate more accurate, grounded answers.",
    "Embeddings are numerical vector representations of text that capture meaning, so similar items are close together in vector space.",
    "Football is the world's most popular sport, a fast-flowing team game where two sides of eleven try to outscore each other using skill, strategy, and teamwork.",
    "Machine learning is a branch of artificial intelligence in which computers learn patterns from data to make predictions or decisions, rather than following explicitly programmed rules."
]

query = "which language can i use to create websites ?"


print("============= QUERY ====================")
print(query)




print("============= KEYWORD SEARCH ====================")


query_words = query.lower().split()

for document in documents:
    document_words = document.lower().split()

    matching_words = [
        word
        for word in query_words
        if word in document_words
    ]

    if matching_words:
        print("\nDocuments")
        print(document)

        print("Matching Words")
        print(matching_words)



print("============= SEMANTIC SEARCH =====================")

embedding_model = "nomic-embed-text"

document_embeddings = ollama.embed(
    model=embedding_model,
    input=documents,
)["embeddings"]


query_embeddings = ollama.embed(
    model=embedding_model,
    input=query,
)["embeddings"][0]


similarity_score = cosine_similarity([query_embeddings], document_embeddings)[0]

print("\n Query embedding dimensions")
print(len(query_embeddings))

print ("\nSimilarity results")

for index, score in enumerate(similarity_score):
    print(f"\nDocument{index + 1}")
    print(documents[index])
    print(
        "Similarity: ",
        round(float(score), 4)
    )