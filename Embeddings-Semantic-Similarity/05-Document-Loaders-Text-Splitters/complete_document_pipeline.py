from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from langchain_ollama import OllamaEmbeddings
from openai.types import embedding_model

pdf_path = "/Users/sahilchhabra/Documents/rich-dad-poor-dad.pdf"

loader = PyPDFLoader(pdf_path)

documents = loader.load()

print("====== PDF Loading ========")
print("Number of pages: ", len(documents))

print("\n ====== First DOCUMENT ======")

print("Page Content: ")
print(documents[0].page_content[:500])
print("\nMetadata: ")
print(documents[0].metadata)


splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50,
)

chunks = splitter.split_documents(documents)

print("\n ====== Text Spliiting =======")
print("Number of chunks: ", len(chunks))



for index, chunk in enumerate(chunks[:3], start=1):
    print(f"\n --- Chunk {index} ---")

    print("Content: ")
    print(chunk.page_content[:300])

    print("Metadata: ")
    print(chunk.metadata)



embedding_model = OllamaEmbeddings(
    model="nomic-embed-text"
)

sample_chunks = chunks[:3]

embeddings = embedding_model.embed_documents(
    [chunk.page_content for chunk in sample_chunks],
)


print("\n====== Embeddings ========")
for index, embedding in enumerate(embeddings, start=1):
    print(f"\n --- Chunk {index} ---")
    print("Vector dimensions: ", len(embedding))
    print("First 5 values: ", embedding[:5])



print("\n ============= Pipeline Summary ======")
print("Pdf pages: ", len(documents))
print("Total chunks: ", len(chunks))
print ("Embeddings generated: ", len(embeddings))

