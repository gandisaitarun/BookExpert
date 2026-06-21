import chromadb
import google.generativeai as genai

from config import GEMINI_API_KEY, DB_DIR, COLLECTION_NAME


class GeminiEmbeddingFunction:
    def __init__(self, api_key, model_name="models/gemini-embedding-001"):
        self.model_name = model_name
        genai.configure(api_key=api_key)

    def name(self):
        return "gemini_embedding_function"

    def _embed(self, texts, task_type):
        vectors = []
        for text in texts:
            result = genai.embed_content(
                model=self.model_name,
                content=text,
                task_type=task_type
            )
            vectors.append(result["embedding"])
        return vectors

    def __call__(self, input):
        return self._embed(input, "retrieval_query")

    def embed_documents(self, input):
        return self._embed(input, "retrieval_document")

    def embed_query(self, input):
        return self._embed(input, "retrieval_query")


def get_collection():
    embedding_fn = GeminiEmbeddingFunction(
        api_key=GEMINI_API_KEY,
        model_name="models/gemini-embedding-001"
    )
    client = chromadb.PersistentClient(path=DB_DIR)
    collection = client.get_collection(
        name=COLLECTION_NAME,
        embedding_function=embedding_fn
    )
    return collection


def build_context(results):
    context = ""
    for doc, meta in zip(results["documents"][0], results["metadatas"][0]):
        context += (
            f"Source: {meta['source']}\n"
            f"Page: {meta['page']}\n\n"
            f"{doc}\n\n"
            f"--------------------\n"
        )
    return context


def query_rag_pipeline(question, n_results=3):
    collection = get_collection()

    results = collection.query(
        query_texts=[question],
        n_results=n_results
    )

    context = build_context(results)

    prompt = f"""You are a document Q&A assistant.

Answer ONLY using the provided context.

If the answer is unavailable say:
"I cannot find the answer in the provided documents."

Context:

{context}

Question:

{question}
"""

    genai.configure(api_key=GEMINI_API_KEY)
    model = genai.GenerativeModel("models/gemini-2.5-flash")
    response = model.generate_content(prompt)

    citations = [
        f"{meta['source']} (page {meta['page']})"
        for meta in results["metadatas"][0]
    ]

    return {
        "answer": response.text,
        "citations": citations
    }
