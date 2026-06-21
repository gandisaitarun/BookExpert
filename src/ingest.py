import os
import chromadb
import google.generativeai as genai
from pypdf import PdfReader
from docx import Document
from tqdm import tqdm

from config import GEMINI_API_KEY, DATA_DIR, DB_DIR, COLLECTION_NAME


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
        return self._embed(input, "retrieval_document")

    def embed_documents(self, input):
        return self._embed(input, "retrieval_document")

    def embed_query(self, input):
        return self._embed(input, "retrieval_query")


# ── Text Extraction ──────────────────────────────────────────────────────────

def extract_pdf_pages(file_path):
    data = []
    reader = PdfReader(file_path)
    for index, page in enumerate(reader.pages):
        text = page.extract_text()
        if text:
            data.append({
                "text": text,
                "metadata": {
                    "source": os.path.basename(file_path),
                    "page": index + 1
                }
            })
    return data


def extract_docx(file_path):
    doc = Document(file_path)
    text = "\n".join(
        para.text
        for para in doc.paragraphs
        if para.text.strip()
    )
    return [{
        "text": text,
        "metadata": {
            "source": os.path.basename(file_path),
            "page": 1
        }
    }]


def load_documents(data_folder):
    documents = []
    for file in os.listdir(data_folder):
        path = os.path.join(data_folder, file)
        if file.endswith(".pdf"):
            documents.extend(extract_pdf_pages(path))
        elif file.endswith(".docx"):
            documents.extend(extract_docx(path))
    return documents


# ── Chunking ─────────────────────────────────────────────────────────────────

def chunk_documents(pages, chunk_size=1000, chunk_overlap=200):
    chunks = []
    for page in pages:
        text = page["text"]
        metadata = page["metadata"]
        start = 0
        while start < len(text):
            end = start + chunk_size
            chunk = text[start:end]
            chunks.append({
                "text": chunk,
                "metadata": metadata
            })
            start += (chunk_size - chunk_overlap)
    return chunks


# ── Vector DB ────────────────────────────────────────────────────────────────

def save_to_vector_db(chunks):
    embedding_fn = GeminiEmbeddingFunction(
        api_key=GEMINI_API_KEY,
        model_name="models/gemini-embedding-001"
    )

    client = chromadb.PersistentClient(path=DB_DIR)

    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        embedding_function=embedding_fn
    )

    batch_size = 100
    for i in tqdm(range(0, len(chunks), batch_size), desc="Storing chunks"):
        batch = chunks[i:i + batch_size]
        collection.upsert(
            ids=[f"id_{i + j}" for j in range(len(batch))],
            documents=[c["text"] for c in batch],
            metadatas=[c["metadata"] for c in batch]
        )


# ── Main Pipeline ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("Loading documents from:", DATA_DIR)
    docs = load_documents(DATA_DIR)

    if not docs:
        print("No PDF or DOCX files found in the data/ folder.")
        exit(1)

    print(f"Loaded {len(docs)} page(s). Chunking...")
    chunks = chunk_documents(docs)
    print(f"Created {len(chunks)} chunk(s). Storing in ChromaDB...")

    save_to_vector_db(chunks)
    print("Documents indexed successfully.")
