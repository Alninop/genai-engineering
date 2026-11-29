from langchain_ollama import ChatOllama
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma

llm = ChatOllama(
    model="qwen2.5:3b"
)

embedding_model = OllamaEmbeddings(
    model="nomic-embed-text"
)

documents = [

    "Python is a high-level programming language known for its simple and readable syntax.",
    "Python has a large ecosystem of libraries for data analysis, automation, and machine learning.",
    "Python is beginner-friendly and widely used in education because it is easy to learn.",
    "Python uses dynamic typing and automatic memory management, so developers write less boilerplate code.",

    "Django is a full-featured Python web framework that follows the 'batteries-included' philosophy.",
    "Django includes a built-in ORM that lets developers work with databases using Python classes instead of raw SQL.",
    "Django ships with an automatic admin panel for managing application data with little extra code.",
    "Django has built-in authentication, including user login, permissions, and password hashing.",

    "Flask is a lightweight Python micro-framework that provides only the essentials for building web apps.",
    "Flask gives developers full flexibility to choose their own database, tools, and project structure.",
    "Flask is a good choice for small apps, REST APIs, and quick prototypes because it is minimal and easy to set up.",
    "Flask uses extensions such as Flask-SQLAlchemy and Flask-Login to add features like databases and authentication only when needed."
]


vector_store = Chroma(

    collection_name="multi_query_demo",
    embedding_function=embedding_model,
)

vector_store.add_texts(
    texts=documents
)

original_query = input("\n Enter your query: ")

print("\n ==================== ORIGINAL QUERY ==================")
print(original_query)



prompt = f"""

You are a helping a document retrieval system.

Generate 3 different search queries for the
following user question.

Each query should approach the same topic from a slightly different angle.

do not answer the question.


Return exactly 3 queries, one per line

User question:
{original_query}
"""

response = llm.invoke(prompt)

generated_queries = [
    query.strip()
    for query in response.content.splitlines()
    if query.strip()
]

print("\n =================== GENERATED QUERIES ==================")

for index, query in enumerate(generated_queries, start=1):
    print(f"{index}. {query}")



all_documents = []

print("\n =================== RETRIEVAL RESULTS ==================")
for index, search_query in enumerate(generated_queries, start=1):
    print(f"\n ------ Query. {index} ------")
    print(search_query)

    results = vector_store.similarity_search(
        search_query,
        k=2
    )

    for document in results:
        all_documents.append(document)

        print("Retrieved: ")
        print(document.page_content)



        # Removing duplicates

unique_documents = []

seen_content = set()

for document in all_documents:
    content = document.page_content

    if content not in seen_content:
        seen_content.add(content)
        unique_documents.append(document)



print("\n =================== UNIQUE RESULTS ==================")


for index, document in enumerate(unique_documents, start=1):
    print(f"RESULT {index}")
    print(document.page_content)