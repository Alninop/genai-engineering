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
    "Python is a popular programming language because its simple syntax makes code easy to read and write.",
    "Python is a versatile programming language with a simple, readable style that makes coding easier.",
    "Flask is a lightweight Python web framework that gives developers flexibility by providing only the essentials and letting them add extensions as needed.",
    "Django is a full-featured Python web framework that follows the 'batteries-included' philosophy, with a built-in ORM, authentication, and admin panel."
]


vector_store = Chroma(

    collection_name="query_transformation_demo",
    embedding_function=embedding_model,
)

vector_store.add_texts(
    texts=documents
)



original_query = input("\n Enter your query: ")

print("\n ==================== ORIGINAL QUERY ==================")
print(original_query)



prompt = f"""

Rewrite the following user question into a concise
search query for retrieving documents.
keep the original meaning.
do not answer the question.

User question:
{original_query}


Search query:
"""

response = llm.invoke(prompt)

transformed_query = response.content.strip()


print("\n =================== TRANSFORMED QUERY ==================")
print(transformed_query)



results = vector_store.similarity_search(
    transformed_query,
    k=3
)

print("\n =================== RETRIEVER ====================")

for index, document in enumerate(results, start=1):
    print(f"RESULT {index}")
    print(document.page_content)