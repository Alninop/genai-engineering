from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma

embedding_model = OllamaEmbeddings(
    model="nomic-embed-text"
)

documents = [
    "Python is a high-level programming language known for its simple and readable syntax.",
    "Python is a popular programming language because its simple syntax makes code easy to read and write.",
    "Python is an easy-to-learn programming language with clean, readable syntax that is great for beginners.",
    "Python is a beginner-friendly programming language that emphasizes readable and simple code.",
    "Python is a widely used programming language valued for its clear syntax and readability.",
    "Python is a versatile programming language with a simple, readable style that makes coding easier.",
    "Flask is a lightweight Python web framework that gives developers flexibility by providing only the essentials and letting them add extensions as needed.",
    "Django is a full-featured Python web framework that follows the 'batteries-included' philosophy, with a built-in ORM, authentication, and admin panel."
]


vector_store = Chroma(

    collection_name="mmr_demo",
    embedding_function=embedding_model,
)

vector_store.add_texts(
    texts=documents
)

retriever = vector_store.as_retriever(
    search_kwargs = {
        "k": 2
    }
)


query = input("\nEnter your question: ")


print("=========== SIMILARITY SEARCH ==========")

similarity_results = vector_store.similarity_search(
    query,
    k=3
)


for index, document in enumerate(similarity_results, start=1):
    print(f"----- Result {index} -------")
    print(document.page_content)



print("\n\n=========== MMR SEARCH ==========")

mmr_results = vector_store.max_marginal_relevance_search(
    query,
    k=3,
    fetch_k=6,
    lambda_mult=0.5
)


for index, document in enumerate(mmr_results, start=1):
    print(f"----- Result {index} -------")
    print(document.page_content)