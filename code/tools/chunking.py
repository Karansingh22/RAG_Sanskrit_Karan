import os
from langchain_community.document_loaders import (
    Docx2txtLoader,
    PyPDFLoader,
    TextLoader
)
from langchain_text_splitters import RecursiveCharacterTextSplitter

LOADERS = {
    ".txt": lambda path: TextLoader(path, encoding="utf-8"),
    ".pdf": PyPDFLoader,
    ".docx": Docx2txtLoader,
}

SPLITTER = RecursiveCharacterTextSplitter(
    chunk_size=900,
    chunk_overlap=120,
    separators=["।।", "।", "\n\n", "\n", " ", ""],
    keep_separator=True,
)


def clean_text(text: str) -> str:
    return " ".join(text.replace("\u200c", "").split())


def load_langchain_documents(file_path):
    ext = os.path.splitext(file_path)[1].lower()
    loader_factory = LOADERS.get(ext)

    if not loader_factory:
        return []

    loader = loader_factory(file_path)
    documents = loader.load()

    for i, doc in enumerate(documents):
        doc.page_content = clean_text(doc.page_content)

        doc.metadata.update({
            "source": os.path.basename(file_path),
            "file_type": ext,
            "doc_id": f"{os.path.basename(file_path)}_{i}",
            "language": "sanskrit",
            "page": doc.metadata.get("page", i)
        })

    return documents


def split_sanskrit_documents(documents, file_hash=None):
    chunks = SPLITTER.split_documents(documents)

    seen = set()
    final_chunks = []

    for i, chunk in enumerate(chunks):
        content = chunk.page_content.strip()

        if not content or content in seen:
            continue
        seen.add(content)

        chunk.metadata.update({
            "chunk_id": f"{file_hash}_{i}" if file_hash else i,
            "length": len(content),
        })

        if file_hash:
            chunk.metadata["file_hash"] = file_hash

        final_chunks.append(chunk)

    return final_chunks