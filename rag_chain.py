from langchain_ollama import ChatOllama

llm = ChatOllama(
    model="gemma3:1b",
    temperature=0
)

def stream_answer(vectorstore, query):

    docs = vectorstore.similarity_search(
        query,
        k=3
    )

    context = "\n\n".join(
        [doc.page_content for doc in docs]
    )

    prompt = f"""
You are a helpful assistant.

Use ONLY the context below.

CONTEXT:
{context}

QUESTION:
{query}

ANSWER:
"""

    for chunk in llm.stream(prompt):
        yield chunk.content