
from src.retrieval.retriever import Retriever
from src.retrieval.bm25_retriever import BM25Retriever
from src.retrieval.query_expander import QueryExpander


class HybridRetriever:

    def __init__(
        self,
        candidate_k=30,
        rrf_k=60,
        use_multi_query=True,
        num_queries=3,
        llm_model="qwen3:1.7b"
    ):

        if not isinstance(candidate_k, int) or candidate_k <= 0:
            raise ValueError("candidate_k doit être un entier positif.")

        if not isinstance(rrf_k, int) or rrf_k <= 0:
            raise ValueError("rrf_k doit être un entier positif.")

        if not isinstance(use_multi_query, bool):
            raise ValueError("use_multi_query doit être un booléen.")

        self.candidate_k = candidate_k
        self.rrf_k = rrf_k
        self.use_multi_query = use_multi_query

        # 1. Recherche sémantique
        self.dense_retriever = Retriever(
            top_k=candidate_k
        )

        # 2. Recherche lexicale
        self.bm25_retriever = BM25Retriever(
            top_k=candidate_k
        )

        # 3. Query Expander
        self.query_expander = None

        if self.use_multi_query:
            self.query_expander = QueryExpander(
                model=llm_model,
                num_queries=num_queries
            )

        print("\n===== INITIALISATION HYBRID RETRIEVER =====")
        print("Candidats par moteur :", candidate_k)
        print("Paramètre RRF :", rrf_k)
        print("Multi-Query activé :", use_multi_query)
        print("Hybrid Retriever initialisé.")

    # ========================================================
    # IDENTIFICATION DES CHUNKS
    # ========================================================

    @staticmethod
    def _get_key(result):

        metadata = result.get("metadata", {})

        return (
            metadata.get("source"),
            metadata.get("page"),
            metadata.get("chunk_index"),
            result.get("content", "").strip()
        )

    # ========================================================
    # FUSION DES RESULTATS
    # ========================================================

    def _merge_results(
        self,
        fused_results,
        retrieved_results,
        retrieval_type,
        query
    ):

        for rank, result in enumerate(retrieved_results, start=1):

            key = self._get_key(result)

            if not result.get("content", "").strip():
                continue

            # Contribution RRF pour ce classement
            contribution = 1.0 / (self.rrf_k + rank)

            if key not in fused_results:

                fused_results[key] = {
                    "content": result["content"],
                    "metadata": result.get("metadata", {}),

                    "dense_rank": None,
                    "dense_similarity": None,

                    "bm25_rank": None,
                    "bm25_score": None,

                    "dense_rrf_score": 0.0,
                    "bm25_rrf_score": 0.0,

                    "rrf_score": 0.0,
                    "matched_queries": []
                }

            item = fused_results[key]

            # Enregistrer la formulation ayant retrouvé le passage
            if query not in item["matched_queries"]:
                item["matched_queries"].append(query)

            if retrieval_type == "dense":

                item["dense_rrf_score"] += contribution

                # Garder le meilleur rang Dense
                if (
                    item["dense_rank"] is None
                    or rank < item["dense_rank"]
                ):
                    item["dense_rank"] = rank

                similarity = result.get("similarity")

                if similarity is not None:

                    current = item["dense_similarity"]

                    if current is None or similarity > current:
                        item["dense_similarity"] = similarity

            elif retrieval_type == "bm25":

                item["bm25_rrf_score"] += contribution

                # Garder le meilleur rang BM25
                if (
                    item["bm25_rank"] is None
                    or rank < item["bm25_rank"]
                ):
                    item["bm25_rank"] = rank

                score = result.get("bm25_score")

                if score is not None:

                    current = item["bm25_score"]

                    if current is None or score > current:
                        item["bm25_score"] = score

            # Score RRF global
            item["rrf_score"] = (
                item["dense_rrf_score"]
                + item["bm25_rrf_score"]
            )

    # ========================================================
    # GENERATION DES REQUETES
    # ========================================================

    def _get_queries(self, question):

        if not self.use_multi_query:
            return [question]

        print("\n===== MULTI-QUERY EXPANSION =====")

        queries = self.query_expander.expand(question)

        # Sécurité : conserver la question originale
        if not queries:
            queries = [question]

        if question not in queries:
            queries.insert(0, question)

        # Éliminer les doublons
        unique_queries = []
        seen = set()

        for query in queries:

            normalized = query.strip().lower()

            if normalized and normalized not in seen:
                seen.add(normalized)
                unique_queries.append(query.strip())

        print("Nombre de requêtes :", len(unique_queries))

        for index, query in enumerate(unique_queries, start=1):
            print(f"{index}. {query}")

        return unique_queries

    # ========================================================
    # RECHERCHE HYBRIDE MULTI-QUERY
    # ========================================================

    def search(self, question, use_multi_query=None):

        if not isinstance(question, str) or not question.strip():
            raise ValueError("La question ne peut pas être vide.")

        question = question.strip()

        # Permet de choisir le mode classique ou Multi-Query
        if use_multi_query is None:
            use_multi_query = self.use_multi_query

        if not isinstance(use_multi_query, bool):
            raise ValueError("use_multi_query doit être un booléen.")

        # Génération des formulations
        if use_multi_query:

            if self.query_expander is None:
                self.query_expander = QueryExpander()

            queries = self._get_queries(question)

        else:
            queries = [question]

        print("\n===== RECHERCHE HYBRIDE MULTI-QUERY =====")

        fused_results = {}

        total_dense = 0
        total_bm25 = 0

        # Recherche pour chaque formulation
        for query_index, query in enumerate(queries, start=1):

            print("\n" + "-" * 70)
            print(f"RECHERCHE {query_index}/{len(queries)}")
            print("Question :", query)

            # Recherche Dense
            dense_results = self.dense_retriever.search(query)

            # Recherche BM25
            bm25_results = self.bm25_retriever.search(query)

            total_dense += len(dense_results)
            total_bm25 += len(bm25_results)

            print("Résultats Dense :", len(dense_results))
            print("Résultats BM25 :", len(bm25_results))

            # Fusion Dense
            self._merge_results(
                fused_results=fused_results,
                retrieved_results=dense_results,
                retrieval_type="dense",
                query=query
            )

            # Fusion BM25
            self._merge_results(
                fused_results=fused_results,
                retrieved_results=bm25_results,
                retrieval_type="bm25",
                query=query
            )

        # Classement global selon RRF
        results = sorted(
            fused_results.values(),
            key=lambda item: item["rrf_score"],
            reverse=True
        )

        # Sélection des meilleurs candidats
        results = results[:self.candidate_k]

        for rank, result in enumerate(results, start=1):
            result["initial_rank"] = rank

        # Statistiques globales
        dense_only = sum(
            1 for item in results
            if item["dense_rank"] is not None
            and item["bm25_rank"] is None
        )

        bm25_only = sum(
            1 for item in results
            if item["dense_rank"] is None
            and item["bm25_rank"] is not None
        )

        common = sum(
            1 for item in results
            if item["dense_rank"] is not None
            and item["bm25_rank"] is not None
        )

        print("\n===== STATISTIQUES GLOBALES =====")
        print("Nombre de requêtes :", len(queries))
        print("Total résultats Dense :", total_dense)
        print("Total résultats BM25 :", total_bm25)
        print("Passages uniques fusionnés :", len(fused_results))
        print("Passages finaux :", len(results))
        print("Passages communs Dense/BM25 :", common)
        print("Passages Dense uniquement :", dense_only)
        print("Passages BM25 uniquement :", bm25_only)

        return results


# ============================================================
# TEST
# ============================================================

if __name__ == "__main__":

    retriever = HybridRetriever(
        candidate_k=30,
        rrf_k=60,
        use_multi_query=True,
        num_queries=3
    )

    questions = [
        "Quels sont les premiers signes de la maladie d'Alzheimer ?",
        "Quels sont les facteurs de risque modifiables de la démence ?",
        "What are the early symptoms of Alzheimer's disease?"
    ]

    for question in questions:

        print("\n" + "=" * 80)
        print("QUESTION ORIGINALE :", question)
        print("=" * 80)

        results = retriever.search(question)

        for index, result in enumerate(results, start=1):

            metadata = result["metadata"]

            print("\nRésultat :", index)
            print("Source :", metadata.get("source"))
            print("Page :", metadata.get("page"))
            print("Langue :", metadata.get("language"))

            print("Dense rank :", result["dense_rank"])
            print("BM25 rank :", result["bm25_rank"])

            print(
                "Score Dense RRF :",
                round(result["dense_rrf_score"], 6)
            )

            print(
                "Score BM25 RRF :",
                round(result["bm25_rrf_score"], 6)
            )

            print(
                "Score RRF global :",
                round(result["rrf_score"], 6)
            )

            print(
                "Nombre de requêtes ayant retrouvé ce passage :",
                len(result["matched_queries"])
            )

            print("Contenu :", result["content"][:300])

    print("\n===== TEST MULTI-QUERY HYBRID TERMINÉ =====")
