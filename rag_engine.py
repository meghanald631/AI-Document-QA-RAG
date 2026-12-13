import numpy as np
from io import BytesIO
from pypdf import PdfReader
from google import genai


EMBEDDING_MODEL = "gemini-embedding-001"
DEFAULT_GENERATION_MODEL = "gemini-3.8-flash"


def get_client(api_key: str):
    return genai.Client(api_key=api_key)


def extract_pdf_pages(pdf_bytes: bytes):
    """Extract readable text page by page, preserving page numbers."""
    reader = PdfReader(BytesIO(pdf_bytes))
    pages = []
    for page_number, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if text:
            pages.append({"page": page_number, "text": text})
    return pages


def split_pages_into_chunks(pages, chunk_size=900, overlap=150):
    """Split page text into overlapping chunks and retain page metadata."""
    chunks = []
    for page in pages:
        text = " ".join(page["text"].split())
        start = 0
        while start < len(text):
            end = min(start + chunk_size, len(text))
            piece = text[start:end].strip()
            if piece:
                chunks.append({"page": page["page"], "text": piece})
            if end == len(text):
                break
            start = end - overlap
    return chunks


def embed_texts(texts, api_key: str):
    """Create Gemini embeddings for document chunks."""
    client = get_client(api_key)
    vectors = []
    for text in texts:
        response = client.models.embed_content(
            model=EMBEDDING_MODEL,
            contents=text,
        )
        vectors.append(response.embeddings[0].values)
    return np.asarray(vectors, dtype=np.float32)


def retrieve_relevant_chunks(question, chunks, document_vectors, api_key: str, top_k=4):
    """Retrieve the most semantically similar chunks using cosine similarity."""
    client = get_client(api_key)
    response = client.models.embed_content(
        model=EMBEDDING_MODEL,
        contents=question,
    )
    query_vector = np.asarray(response.embeddings[0].values, dtype=np.float32)

    doc_norms = np.linalg.norm(document_vectors, axis=1)
    query_norm = np.linalg.norm(query_vector)
    similarities = (document_vectors @ query_vector) / (doc_norms * query_norm + 1e-10)

    best_indices = np.argsort(similarities)[::-1][:top_k]
    return [
        {**chunks[int(index)], "similarity": float(similarities[int(index)])}
        for index in best_indices
    ]


def answer_question(question, retrieved_chunks, api_key: str):
    """Generate an answer using only retrieved document passages."""
    client = get_client(api_key)
    context = "\n\n".join(
        f"[Page {chunk['page']}]\n{chunk['text']}" for chunk in retrieved_chunks
    )

    prompt = f"""
You are a document question-answering assistant.
Answer the user's question using only the CONTEXT below.
If the answer is not present in the context, say:
"I couldn't find that information in the uploaded document."
Do not invent facts. Keep the answer clear and concise.
Mention page numbers when useful.

CONTEXT:
{context}

QUESTION:
{question}
"""
    model_name = __import__("os").getenv("GEMINI_MODEL", DEFAULT_GENERATION_MODEL)
    response = client.models.generate_content(
        model=model_name,
        contents=prompt,
    )
    return response.text or "The model did not return a text answer."
