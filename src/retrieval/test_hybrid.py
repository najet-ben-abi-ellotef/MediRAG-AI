
from src.retrieval.hybrid_retriever import HybridRetriever


retriever = HybridRetriever(candidate_k=15)

question = "Quels sont les premiers symptômes de la maladie d'Alzheimer ?"

results = retriever.search(question)

print("\nQUESTION :", question)
print("\nRÉSULTATS DE LA RECHERCHE HYBRIDE RRF :")

for result in results:

    metadata = result["metadata"]

    print("\n" + "=" * 75)
    print("Rang final :", result["initial_rank"])
    print("Score RRF :", round(result["rrf_score"], 6))
    print("Rang Dense :", result["dense_rank"])
    print("Similarité Dense :", result["dense_similarity"])
    print("Rang BM25 :", result["bm25_rank"])
    print("Score BM25 :", result["bm25_score"])
    print("Source :", metadata.get("source"))
    print("Page :", metadata.get("page"))
    print("Contenu :", result["content"][:400])
