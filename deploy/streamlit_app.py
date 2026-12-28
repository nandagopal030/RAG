"""Hosted version of the app: visitors upload a PDF and ask questions about it."""

import os

import numpy as np
import streamlit as st
from chromadb.utils.embedding_functions import DefaultEmbeddingFunction
from groq import Groq
from pypdf import PdfReader

MODEL = "openai/gpt-oss-20b"
MAX_FILE_MB = 20
MAX_CHUNKS = 1500
CHUNK_SIZE = 1000  # characters; the small embedding model reads only short passages
CHUNK_OVERLAP = 150
TOP_K = 4

SYSTEM_PROMPT = (
    "You are an assistant for question-answering tasks. Use the retrieved context to answer "
    "the question. If you don't know the answer, just say that you don't know. "
    "Use three sentences maximum and keep the answer concise."
)


def get_api_key():
    try:
        return st.secrets["GROQ_API_KEY"]
    except (KeyError, FileNotFoundError):
        return os.getenv("GROQ_API_KEY")


@st.cache_resource
def get_embedder():
    """all-MiniLM-L6-v2 on ONNX: small enough for free hosting."""
    return DefaultEmbeddingFunction()


def embed(texts):
    vectors = []
    for start in range(0, len(texts), 64):
        vectors.extend(get_embedder()(texts[start:start + 64]))
    matrix = np.array(vectors, dtype=np.float32)
    return matrix / np.linalg.norm(matrix, axis=1, keepdims=True)


def split_pdf(file):
    """Return (page_number, text) chunks."""
    chunks = []
    for number, page in enumerate(PdfReader(file).pages, start=1):
        text = (page.extract_text() or "").strip()
        for start in range(0, len(text), CHUNK_SIZE - CHUNK_OVERLAP):
            chunks.append((number, text[start:start + CHUNK_SIZE]))
        if len(chunks) > MAX_CHUNKS:
            raise ValueError("This PDF is too long. Try one under about 300 pages.")
    if not chunks:
        raise ValueError("No text found. Scanned PDFs need OCR first.")
    return chunks


st.set_page_config(page_title="Academic QA", layout="centered")
st.title("💬 Academic QA")

api_key = get_api_key()
if not api_key:
    st.error("GROQ_API_KEY is missing. Add it in the app's secrets.")
    st.stop()

uploaded = st.file_uploader(f"Upload a PDF (up to {MAX_FILE_MB} MB)", type="pdf")
if uploaded is None:
    st.info("Upload a PDF to start asking questions about it.")
    st.stop()
if uploaded.size > MAX_FILE_MB * 1024 * 1024:
    st.error(f"That file is larger than {MAX_FILE_MB} MB.")
    st.stop()

# Index once per uploaded file; each visitor's index lives only in their session.
file_key = (uploaded.name, uploaded.size)
if st.session_state.get("file_key") != file_key:
    with st.spinner("Reading your PDF..."):
        try:
            chunks = split_pdf(uploaded)
            vectors = embed([text for _, text in chunks])
        except Exception as error:
            st.error(f"Could not read this PDF: {error}")
            st.stop()
    st.session_state.update(file_key=file_key, chunks=chunks, vectors=vectors, messages=[])

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if prompt := st.chat_input("Ask a question about your PDF..."):
    history = st.session_state.messages[-6:]
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                scores = st.session_state.vectors @ embed([prompt])[0]
                best = [st.session_state.chunks[i] for i in np.argsort(scores)[::-1][:TOP_K]]
                context = "\n\n".join(text for _, text in best)
                response = Groq(api_key=api_key).chat.completions.create(
                    model=MODEL,
                    temperature=0.0,
                    max_tokens=1500,
                    messages=[
                        {"role": "system", "content": SYSTEM_PROMPT},
                        *history,
                        {"role": "user", "content": f"Context: {context}\n\nQuestion: {prompt}"},
                    ],
                )
                pages = ", ".join(str(n) for n in dict.fromkeys(n for n, _ in best))
                answer = f"{response.choices[0].message.content}\n\n**Reference pages**: {pages}"
                st.markdown(answer)
                st.session_state.messages.append({"role": "assistant", "content": answer})
            except Exception as error:
                st.error(f"An error occurred while processing your request: {error}")
