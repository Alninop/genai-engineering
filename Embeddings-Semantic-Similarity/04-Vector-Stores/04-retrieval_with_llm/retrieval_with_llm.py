from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings
from langchain_ollama import ChatOllama


embedding_model = OllamaEmbeddings(
    model = "nomic-embed-text",
)

#
# documents = [
#
#     "Python is a popular programming language.",
#     "Java is widely used for enterprise application development.",
#     "Machine Learning allows computers to learn patterns from data",
#     "Deep learning is a subset of machine learning that auses neural networks.",
#     "Aritficial intelligence is being used in many industries"
# ]


documents = [
    "Pythons are large, non-venomous snakes that kill their prey by squeezing it.",
    "They live in Africa, Asia, and Australia, usually in forests, grasslands, and near water.",
    "They eat rodents, birds, and sometimes larger mammals, swallowing them whole.",
    "Female pythons lay eggs and stay coiled around them to keep them warm until they hatch."
]

vector_store = Chroma(
    collection_name = "llm_retrieval_collection",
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


query = input("Enter your question: ")

retrieved_documents = retriever.invoke(query)


context = "\n\n".join(
    document.page_content
    for document in retrieved_documents
)

prompt = f"""
Context: 
{context}

Question: 
{query}

Answer:
"""



llm = ChatOllama(
    model = "qwen2.5:3b"
)


response = llm.invoke(prompt)

print("\n ANSWER")
print(response.content)