
from src.retrieval.bm25_retriever import BM25Retriever


retriever = BM25Retriever(top_k=15)

question = "Quels sont les premiers symptômes de la maladie d'Alzheimer ?"

results = retriever.search(question)

print("\nQUESTION :", question)
print("\nRÉSULTATS BM25 :")

for result in results:
    print("\n" + "=" * 70)
    print("Rang :", result["bm25_rank"])
    print("Score :", round(result["bm25_score"], 4))
    print("Source :", result["metadata"].get("source"))
    print("Page :", result["metadata"].get("page"))
    print("Contenu :", result["content"][:500])
