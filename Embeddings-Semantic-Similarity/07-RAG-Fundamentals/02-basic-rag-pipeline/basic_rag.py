
from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings
from langchain_ollama import ChatOllama


embedding_model = OllamaEmbeddings(
    model="nomic-embed-text"
)

documents = [
    "Python is a high-level, interpreted programming language known for its readable syntax and wide use in data science, web development, and automation.",
    "Java is an object-oriented, platform-independent language that compiles to bytecode and runs on the JVM, making it popular for enterprise and Android applications.",
    "Retrieval-Augmented Generation (RAG) is a technique where a language model retrieves relevant documents from an external source and uses them as context to generate more accurate, grounded answers.",
    "Embeddings are numerical vector representations of text that capture meaning, so similar items are close together in vector space.",
    "New york is a good city"
]


vector_store = Chroma(

    collection_name="basic_rag_demo",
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

question = input("Ask a question: ")

retrieved_documents = retriever.invoke(question)


context = "\n\n".join(
    document.page_content
    for document in retrieved_documents
)


print("======================= Retrieved context ===============")
print(context)



prompt = f"""

Answer the question using only the provided context.


Context
{context}

Question:
{question}


Answer:
"""



llm = ChatOllama(
    model="qwen2.5:3b"
)


response = llm.invoke(prompt)


print("\n ============================= FINAL ANSWER ===========================")
print(response.content)