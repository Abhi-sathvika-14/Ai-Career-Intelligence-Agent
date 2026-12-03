"""Local knowledge-retrieval tool wrappers."""

from app.rag.retriever import RetrievedKnowledge, create_retriever


def retrieve_knowledge(
    query: str,
    top_k: int = 3,
) -> list[RetrievedKnowledge]:
    """Retrieve relevant local knowledge for a natural-language query.

    Args:
        query: Natural-language question or topic to search for.
        top_k: Maximum number of relevant knowledge items to return.

    Returns:
        Retrieved knowledge items with their relevance scores. Empty queries
        return an empty list.

    Raises:
        TypeError: If the query or result limit has an invalid type.
    """
    if not isinstance(query, str):
        raise TypeError("query must be a string")
    if not isinstance(top_k, int) or isinstance(top_k, bool):
        raise TypeError("top_k must be an integer")
    if not query.strip():
        return []

    return create_retriever().retrieve(query, top_k=top_k)
