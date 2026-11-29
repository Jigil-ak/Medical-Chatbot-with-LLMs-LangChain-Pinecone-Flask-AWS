import hashlib
import os
from typing import List, Literal, Optional

from dotenv import load_dotenv
from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader
from langchain_core.documents import Document
from langchain_nvidia_ai_endpoints import ChatNVIDIA, NVIDIAEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter


def _resolve_nvidia_api_key(api_key: Optional[str] = None) -> str:
    """Load and return the NVIDIA API key from argument, env, or .env."""
    load_dotenv()
    resolved_key = api_key or os.getenv("NVIDIA_API_KEY")
    if not resolved_key:
        raise ValueError(
            "NVIDIA_API_KEY not found. Set it in your .env file or environment."
        )
    return resolved_key


# --------------------------------
# Load PDF files
# --------------------------------
def load_pdf_files(data: str) -> List[Document]:
    """Load all PDF files from the specified directory."""
    loader = DirectoryLoader(
        data,
        glob="*.pdf",
        loader_cls=PyPDFLoader,
    )
    return loader.load()


# --------------------------------
# Reduce metadata
# --------------------------------
def filter_to_minimal_docs(docs: List[Document]) -> List[Document]:
    """Return documents retaining only the ``source`` field in metadata."""
    minimal_docs: List[Document] = []

    for doc in docs:
        src = doc.metadata.get("source")
        minimal_docs.append(
            Document(
                page_content=doc.page_content,
                metadata={"source": src},
            )
        )

    return minimal_docs


# --------------------------------
# Split documents into token chunks
# --------------------------------
def text_split(
    minimal_docs: List[Document],
    chunk_tokens: int = 400,
    overlap_tokens: int = 60,
    min_chars: int = 50,
) -> List[Document]:
    """Split documents into token-bounded chunks with clean metadata and deterministic IDs."""
    splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        encoding_name="cl100k_base",
        chunk_size=chunk_tokens,
        chunk_overlap=overlap_tokens,
        separators=["\n## ", "\n### ", "\n\n", "\n", ". ", " ", ""],
        add_start_index=True,
    )

    raw_chunks = splitter.split_documents(minimal_docs)

    chunks: List[Document] = []
    for i, chunk in enumerate(raw_chunks):
        text = chunk.page_content.strip()
        if len(text) < min_chars:
            continue

        source = chunk.metadata.get("source") or "unknown"
        start = chunk.metadata.get("start_index", 0)
        if start is None:
            start = 0

        # Deterministic ID prevents duplicate vectors when re-indexing into Pinecone
        chunk_id = hashlib.md5(f"{source}-{start}-{text[:50]}".encode()).hexdigest()

        chunks.append(
            Document(
                page_content=text,
                metadata={
                    "source": source,
                    "chunk_index": i,
                    "start_index": start,
                    "chunk_id": chunk_id,
                },
            )
        )

    return chunks


# --------------------------------
# NVIDIA Embeddings
# --------------------------------
def download_embeddings(
    model_name: str = "nvidia/nemotron-3.5-embed-1b",
    truncate: Literal["NONE", "START", "END"] = "END",
    api_key: Optional[str] = None,
) -> NVIDIAEmbeddings:
    """Initialize and return the NVIDIA embedding model."""
    resolved_key = _resolve_nvidia_api_key(api_key)
    return NVIDIAEmbeddings(
        model=model_name,
        truncate=truncate,
        api_key=resolved_key,
    )


# --------------------------------
# NVIDIA LLM
# --------------------------------
def load_llm(
    model_name: str = "nvidia/nemotron-3.5-super-vl-120b-a12b",
    temperature: float = 0.2,
    max_completion_tokens: int = 1024,
    api_key: Optional[str] = None,
) -> ChatNVIDIA:
    """Initialize and return the NVIDIA chat model."""
    resolved_key = _resolve_nvidia_api_key(api_key)
    return ChatNVIDIA(
        model=model_name,
        temperature=temperature,
        max_completion_tokens=max_completion_tokens,
        api_key=resolved_key,
    )
