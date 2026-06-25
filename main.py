import os

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings


from langchain_community.vectorstores import FAISS
# CHANGE 1: Import ChatOllama instead of ChatOpenAI
from langchain_ollama import ChatOllama 






# ==========================
# CONFIGURATION
# ==========================

PDF_PATH = "Data/rag.pdf"      # Your PDF file
FAISS_PATH = "fais"


# ==========================
# LOAD PDF
# ==========================

print("Loading PDF...")

loader = PyPDFLoader(PDF_PATH)
documents = loader.load()

print(f"Pages Loaded: {len(documents)}")


# ==========================
# SPLIT DOCUMENTS
# ==========================

print("Splitting text into chunks...")

splitter = RecursiveCharacterTextSplitter(
    chunk_size=300, #1000
    chunk_overlap=50    #300
)

chunks = splitter.split_documents(documents)

print(f"Chunks Created: {len(chunks)}")

if len(chunks) == 0:
    print("No chunks generated!")
    exit()


# ==========================
# CREATE EMBEDDINGS
# ==========================

print("Loading embedding model...")

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)




# ==========================
# CREATE / LOAD FAISS
# ==========================

if os.path.exists(FAISS_PATH):

    print("Loading existing FAISS index...")

    vectorstore = FAISS.load_local(
        FAISS_PATH,
        embeddings,
        allow_dangerous_deserialization=True
    )

else:

    print("Creating FAISS index...")

    vectorstore = FAISS.from_documents(
        chunks,
        embeddings
    )

    vectorstore.save_local(FAISS_PATH)

    print("FAISS index saved.")


# ==========================
# INITIALIZE OLLAMA
# ==========================

# CHANGE 2: Replace Grok setup with Ollama configuration
print("Connecting to Ollama...")

# Make sure you have run `ollama run llama3` (or your preferred model) in your terminal first
llm = ChatOllama(
    model="gemma3:1b", 
    temperature=0
)

print("RAG System Ready!")
print("Type 'exit' to quit.\n")


# ==========================
# QUESTION ANSWERING LOOP
# ==========================

while True:

    query = input("Ask Question: ").strip()

    if query.lower() == "exit":
        print("Goodbye!")
        break

    try:

        # Retrieve relevant chunks
        docs = vectorstore.similarity_search(
            query,
            k=3
        )

        context = "\n\n".join(
            [doc.page_content for doc in docs]
        )

        prompt = f"""
You are a helpful assistant.

Use ONLY the context below to answer.

CONTEXT:
{context}

QUESTION:
{query}

ANSWER:
"""

        response = llm.invoke(prompt)

        print("\n" + "=" * 60)
        print("ANSWER:")
        print(response.content)
        print("=" * 60 + "\n")

    except Exception as e:
        print(f"\nError: {e}\n")








