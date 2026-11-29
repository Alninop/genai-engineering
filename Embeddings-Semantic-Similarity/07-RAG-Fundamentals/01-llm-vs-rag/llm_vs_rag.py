from langchain_ollama import ChatOllama


llm = ChatOllama(
    model="qwen2.5:3b"
)

question = input("Ask a Question: ")


response = llm.invoke(question)


print("\n==============  LLM Response ==============")
print(response.content)