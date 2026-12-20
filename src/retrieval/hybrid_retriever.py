
from src.retrieval.retriever import Retriever
from src.retrieval.bm25_retriever import BM25Retriever


class HybridRetriever:

    def __init__(self, candidate_k=15, rrf_k=60):

        self.candidate_k = candidate_k
        self.rrf_k = rrf_k

        # Moteur de recherche sémantique
        self.dense_retriever = Retriever(top_k=candidate_k)

        # Moteur de recherche lexical
        self.bm25_retriever = BM25Retriever(top_k=candidate_k)

        print("Hybrid Retriever initialisé.")

    @staticmethod
    def _get_key(result):
        """
        Identifie un chunk de manière commune
        dans les résultats dense et BM25.
        """
        metadata = result.get("metadata", {})

        return (
            metadata.get("source"),
            metadata.get("page"),
            metadata.get("chunk_index"),
            result.get("content", "")
        )

    def search(self, question):

        # 1. Recherche dense
        dense_results = self.dense_retriever.search(question)

        # 2. Recherche lexicale
        bm25_results = self.bm25_retriever.search(question)

        # 3. Fusion des résultats avec RRF
        fused_results = {}

        for rank, result in enumerate(dense_results, start=1):

            key = self._get_key(result)

            fused_results[key] = {
                "content": result["content"],
                "metadata": result.get("metadata", {}),
                "dense_rank": rank,
                "dense_similarity": result.get("similarity"),
                "bm25_rank": None,
                "bm25_score": None,
                "rrf_score": 1 / (self.rrf_k + rank)
            }

        for rank, result in enumerate(bm25_results, start=1):

            key = self._get_key(result)

            if key in fused_results:

                fused_results[key]["bm25_rank"] = rank
                fused_results[key]["bm25_score"] = result["bm25_score"]

                fused_results[key]["rrf_score"] += (
                    1 / (self.rrf_k + rank)
                )

            else:

                fused_results[key] = {
                    "content": result["content"],
                    "metadata": result.get("metadata", {}),
                    "dense_rank": None,
                    "dense_similarity": None,
                    "bm25_rank": rank,
                    "bm25_score": result["bm25_score"],
                    "rrf_score": 1 / (self.rrf_k + rank)
                }

        # 4. Classement final selon le score RRF
        results = sorted(
            fused_results.values(),
            key=lambda item: item["rrf_score"],
            reverse=True
        )

        # 5. Conserver les meilleurs candidats
        results = results[:self.candidate_k]

        for rank, result in enumerate(results, start=1):
            result["initial_rank"] = rank

        return results
