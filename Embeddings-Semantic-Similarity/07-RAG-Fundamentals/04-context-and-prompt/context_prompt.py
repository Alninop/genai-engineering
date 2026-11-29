
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_ollama import ChatOllama


embedding_model = OllamaEmbeddings(
    model="nomic-embed-text"
)



documents = [
    "Python is a high-level, interpreted programming language known for its readable syntax and wide use in data science, web development, and automation.",
    "Java is an object-oriented, platform-independent language that compiles to bytecode and runs on the JVM, making it popular for enterprise and Android applications.",
    "Retrieval-Augmented Generation (RAG) is a technique where a language model retrieves relevant documents from an external source and uses them as context to generate more accurate, grounded answers.",
    "Embeddings are numerical vector representations of text that capture meaning, so similar items are close together in vector space."
]


vector_store = Chroma(

    collection_name="context_prompt_demo",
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


question = input("Enter your question: ")


retrieved_documents = retriever.invoke(question)


context = "\n\n".join(
    document.page_content
    for document in retrieved_documents
)


print("======================= Retrieved context ===============")
print(context)



prompt = f"""

you are a helpful question-answering assistant

use the provided context to answer the user question.

RULES:
- Use the contex as the primary source of information.
- Do not invent facts that are not supported by th context.
- If the answer is not present in the context, say:
    "I could not find the answer in the provided context."

Context
{context}

Question:
{question}


Answer:
"""


print("\n =============== PROMPT ===============")
print(prompt)




llm = ChatOllama(
    model="qwen2.5:3b"
)


response = llm.invoke(prompt)


print("\n ============================= FINAL ANSWER ===========================")
print(response.content)