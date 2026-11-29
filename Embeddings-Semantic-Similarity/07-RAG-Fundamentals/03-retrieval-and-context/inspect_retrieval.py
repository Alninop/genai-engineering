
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

    collection_name="retrieval_inspection_demo",
    embedding_function=embedding_model,
)

vector_store.add_texts(
    texts=documents
)


question = input("Enter your question: ")

results = vector_store.similarity_search_with_score(
    question,
    k=3
)


# query_embedding = embedding_model.embed_query(
#     question
# )



print("\n ================ QUERY ==================")
print(question)


# print("\n ================ EMBEDDING ==================")
# print("Vector Dimensions: ", len(query_embedding))
#
# print("\n first 5 values")
# print(query_embedding[:5])



print("\n ================ RETRIEVAL Results==================")



for index, (document, score) in enumerate(results, start=1):

    print(f"\n ------- Result {index}")
    print("Distance: ", round(float(score), 4))
    print("Content: ")
    print(document.page_content)



context = "\n\n".join(
    document.page_content
    for document, score in results
)


print("======================= context ===============")
print(context)


prompt = f"""
you are a helpful assistant
Answer the question using only the provided context.


Context
{context}

Question:
{question}


Answer:
"""

print("\n ============== PROMPT SENT TO LLM ===============")
print(prompt)


llm = ChatOllama(
    model="qwen2.5:3b"
)

response = llm.invoke(prompt)

print("\n ============================= FINAL ANSWER ===========================")
print(response.content)