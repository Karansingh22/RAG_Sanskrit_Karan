import os
import hashlib
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from tools.chunking import load_langchain_documents, split_sanskrit_documents

embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
    model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": True},
)

DB_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../data/chroma_db"))
os.makedirs(DB_PATH, exist_ok=True)

vectorstore = Chroma(
    collection_name="sanskrit_collection",
    persist_directory=DB_PATH,
    embedding_function=embedding_model,
)


def get_file_hash(file_path):
    with open(file_path, "rb") as f:
        digest = hashlib.md5(f.read()).hexdigest()[:8]
    return f"{os.path.basename(file_path)}_{digest}"


def ingest_document(file_path, domain="general"):
    file_hash = get_file_hash(file_path)

    if vectorstore.get(where={"file_hash": file_hash}, limit=1)["ids"]:
        return False, "Already indexed"

    documents = load_langchain_documents(file_path)
    chunks = split_sanskrit_documents(documents, file_hash=file_hash)

    if not chunks:
        return False, "No chunks created"

    ids = []

    for i, doc in enumerate(chunks):
        doc.metadata.update({
            "domain": domain,
        })
        ids.append(doc.metadata["chunk_id"])

    vectorstore.add_documents(chunks, ids=ids)

    return True, f"Indexed {len(chunks)} chunks"