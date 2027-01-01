
import json
from functools import lru_cache

from langchain.tools import tool
from src.retrieval.reranker import Reranker


@lru_cache(maxsize=1)
def get_reranker():
    """Initialise le Reranker une seule fois."""
    return Reranker(
        candidate_k=15,
        top_k=5,
        use_multi_query=True
    )


@tool("search_medical_documents")
def search_medical_documents(question: str) -> str:
    """Recherche des informations médicales dans les PDF NeuroMind AI."""

    if not question or not question.strip():
        return json.dumps({
            "success": False,
            "message": "La question est vide.",
            "results": []
        }, ensure_ascii=False)

    try:
        reranker = get_reranker()
        chunks = reranker.search(question.strip())

        print("\n========== PASSAGES RECUPERES ==========")

        results = []

        for index, chunk in enumerate(chunks, start=1):
            metadata = chunk.get("metadata", {})

            print(f"\n[D{index}]")
            print("Source :", metadata.get("source"))
            print("Page :", metadata.get("page"))
            print("Score :", chunk.get("rerank_score"))
            print("Contenu :", chunk.get("content", ""))

            results.append({
                "id": index,
                "content": chunk.get("content", ""),
                "source": metadata.get("source", "Inconnue"),
                "page": metadata.get("page", "Inconnue"),
                "language": metadata.get("language", "Inconnue"),
                "rerank_score": chunk.get("rerank_score"),
                "rrf_score": chunk.get("rrf_score")
            })

        return json.dumps({
            "success": True,
            "question": question,
            "retrieved_count": len(results),
            "results": results
        }, ensure_ascii=False, indent=2)

    except Exception as error:
        print("\nERREUR DOCUMENT TOOL :", str(error))

        return json.dumps({
            "success": False,
            "message": f"Erreur de recherche documentaire : {str(error)}",
            "results": []
        }, ensure_ascii=False)
