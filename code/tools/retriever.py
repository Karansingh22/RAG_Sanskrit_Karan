from tools.embedding import vectorstore


def retrieve_context(query: str, top_k: int = 3, max_chars: int = 2000):
    docs = vectorstore.similarity_search(query, k=top_k)

    if not docs:
        return "No relevant documents found."

    seen = set()
    context_blocks = []
    total_chars = 0

    for doc in docs:
        content = doc.page_content.strip()

        if content in seen:
            continue
        seen.add(content)

        block = (
            f"[Source: {doc.metadata.get('source')} | "
            f"Chunk: {doc.metadata.get('chunk_id')}]\n"
            f"{content}"
        )

        if total_chars + len(block) > max_chars:
            break

        context_blocks.append(block)
        total_chars += len(block)

    return "\n\n".join(context_blocks)


def retrieve_context_with_metadata(query: str, top_k: int = 3):
    results = vectorstore.similarity_search_with_relevance_scores(query, k=top_k)

    output = []
    for doc, score in results:
        output.append({
            "content": doc.page_content,
            "source": doc.metadata.get("source"),
            "chunk_index": doc.metadata.get("chunk_id"),  # Mapping chunk_id to chunk_index
            "domain": doc.metadata.get("domain"),
            "page": doc.metadata.get("page"),
            "language": doc.metadata.get("language", "sanskrit"),
            "file_type": doc.metadata.get("file_type"),
            "doc_id": doc.metadata.get("doc_id"),
            "relevance_score": round(float(score), 4),
        })

    return output


def retrieve_unified(query: str, top_k: int = 3, max_chars: int = 2000):
    """
    Returns both formatted context string and raw metadata list.
    """
    results = vectorstore.similarity_search_with_relevance_scores(query, k=top_k)

    metadata_list = []
    seen = set()
    context_blocks = []
    total_chars = 0

    for doc, score in results:
        content = doc.page_content.strip()

        # Build metadata for UI
        meta = {
            "content": doc.page_content,
            "source": doc.metadata.get("source"),
            "chunk_index": doc.metadata.get("chunk_id"),
            "domain": doc.metadata.get("domain"),
            "page": doc.metadata.get("page"),
            "language": doc.metadata.get("language", "sanskrit"),
            "file_type": doc.metadata.get("file_type"),
            "doc_id": doc.metadata.get("doc_id"),
            "relevance_score": round(float(score), 4),
        }
        metadata_list.append(meta)

        # Build context for LLM
        if content in seen:
            continue
        seen.add(content)

        block = (
            f"[Source: {meta['source']} | "
            f"Chunk: {meta['chunk_index']}]\n"
            f"{content}"
        )

        if total_chars + len(block) > max_chars:
            continue  # Keep adding to metadata_list but skip adding to context_blocks if too long

        context_blocks.append(block)
        total_chars += len(block)

    context_str = "\n\n".join(context_blocks) if context_blocks else "No relevant documents found."

    return context_str, metadata_list