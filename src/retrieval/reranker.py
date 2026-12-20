
from sentence_transformers import CrossEncoder

from src.retrieval.hybrid_retriever import HybridRetriever


# ============================================================
# CONFIGURATION
# ============================================================

RERANKER_MODEL = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"


class Reranker:

    def __init__(self, candidate_k=15, top_k=10):

        if candidate_k <= 0 or top_k <= 0:
            raise ValueError(
                "Les valeurs de candidate_k et top_k doivent être positives."
            )

        if top_k > candidate_k:
            raise ValueError(
                "top_k ne peut pas dépasser candidate_k."
            )

        print("\n===== INITIALISATION DU RERANKER =====")

        self.candidate_k = candidate_k
        self.top_k = top_k

        # 1. Initialiser la recherche hybride
        self.retriever = HybridRetriever(
            candidate_k=candidate_k,
            rrf_k=60
        )

        # 2. Charger le Cross-Encoder
        print("\nChargement du modèle Cross-Encoder...")

        self.model = CrossEncoder(
            RERANKER_MODEL,
            max_length=512,
            device="cpu"
        )

        print("Reranker initialisé avec succès.")
        print("Modèle :", RERANKER_MODEL)
        print("Candidats :", candidate_k)
        print("Résultats finaux :", top_k)

    # ========================================================
    # RECHERCHE HYBRIDE ET RECLASSEMENT
    # ========================================================

    def search(self, question, debug=False):

        if not isinstance(question, str) or not question.strip():
            raise ValueError("La question ne peut pas être vide.")

        question = question.strip()

        print("\nRecherche hybride avec ChromaDB + BM25 + RRF...")

        # 1. Récupération des candidats hybrides
        candidates = self.retriever.search(question)

        if not candidates:
            print("Aucun passage retrouvé.")
            return []

        print("Nombre de candidats hybrides :", len(candidates))

        # 2. Préserver le classement initial RRF
        for index, chunk in enumerate(candidates, start=1):

            chunk["initial_rank"] = index

            # Compatibilité avec les anciens affichages
            chunk["similarity"] = chunk.get("dense_similarity")

        if debug:
            self.display_initial_candidates(candidates)

        # 3. Préparer les paires question / passage
        valid_candidates = []

        pairs = []

        for chunk in candidates:

            content = chunk.get("content", "").strip()

            if not content:
                continue

            valid_candidates.append(chunk)
            pairs.append((question, content))

        if not pairs:
            print("Aucun passage valide à réévaluer.")
            return []

        # 4. Calculer les scores Cross-Encoder
        print("\nRéévaluation des passages avec Cross-Encoder...")

        try:

            scores = self.model.predict(
                pairs,
                batch_size=8,
                show_progress_bar=False
            )

        except Exception as error:

            print("Erreur pendant le calcul des scores :", error)
            raise

        if len(scores) != len(pairs):
            raise ValueError(
                "Le nombre de scores ne correspond pas "
                "au nombre de passages."
            )

        # 5. Associer les scores aux passages
        reranked_chunks = []

        for chunk, score in zip(valid_candidates, scores):

            result = chunk.copy()
            result["rerank_score"] = float(score)

            reranked_chunks.append(result)

        # 6. Trier par score Cross-Encoder décroissant
        reranked_chunks.sort(
            key=lambda item: item["rerank_score"],
            reverse=True
        )

        # 7. Enregistrer le nouveau classement
        for index, chunk in enumerate(reranked_chunks, start=1):
            chunk["rerank_rank"] = index

        # 8. Afficher les résultats
        if debug:
            self.display_reranked_candidates(reranked_chunks)

        # 9. Retourner les meilleurs passages
        final_results = reranked_chunks[:self.top_k]

        return final_results

    # ========================================================
    # AFFICHAGE AVANT RERANKING
    # ========================================================

    @staticmethod
    def display_initial_candidates(candidates):

        print("\n" + "=" * 90)
        print("CLASSEMENT INITIAL - RECHERCHE HYBRIDE RRF")
        print("=" * 90)

        for chunk in candidates:

            metadata = chunk.get("metadata", {})

            print("\n" + "-" * 80)

            print("Rang initial RRF :", chunk["initial_rank"])
            print("Source :", metadata.get("source"))
            print("Page :", metadata.get("page"))
            print("Langue :", metadata.get("language"))

            print(
                "Rang Dense :",
                chunk.get("dense_rank")
            )

            print(
                "Similarité Dense :",
                chunk.get("dense_similarity")
            )

            print(
                "Rang BM25 :",
                chunk.get("bm25_rank")
            )

            print(
                "Score BM25 :",
                chunk.get("bm25_score")
            )

            print(
                "Score RRF :",
                round(chunk.get("rrf_score", 0), 6)
            )

            print("\nContenu :")
            print(chunk.get("content", "")[:350])

    # ========================================================
    # AFFICHAGE APRES RERANKING
    # ========================================================

    @staticmethod
    def display_reranked_candidates(candidates):

        print("\n" + "=" * 90)
        print("CLASSEMENT COMPLET APRES CROSS-ENCODER")
        print("=" * 90)

        for chunk in candidates:

            metadata = chunk.get("metadata", {})

            initial_rank = chunk["initial_rank"]
            new_rank = chunk["rerank_rank"]

            movement = initial_rank - new_rank

            if movement > 0:
                movement_text = f"+{movement} positions"

            elif movement < 0:
                movement_text = f"{movement} positions"

            else:
                movement_text = "Position inchangée"

            print("\n" + "-" * 80)

            print("Nouveau rang :", new_rank)
            print("Ancien rang :", initial_rank)
            print("Évolution :", movement_text)

            print("Source :", metadata.get("source"))
            print("Page :", metadata.get("page"))
            print("Langue :", metadata.get("language"))

            print(
                "Score Cross-Encoder :",
                round(chunk["rerank_score"], 4)
            )

            print(
                "Score RRF :",
                round(chunk.get("rrf_score", 0), 6)
            )

            print("\nContenu :")
            print(chunk.get("content", "")[:350])

    # ========================================================
    # AFFICHAGE DES RESULTATS FINAUX
    # ========================================================

    @staticmethod
    def display_final_results(question, results):

        print("\n" + "=" * 90)
        print("RESULTATS FINAUX APRES RERANKING")
        print("QUESTION :", question)
        print("=" * 90)

        for index, chunk in enumerate(results, start=1):

            metadata = chunk.get("metadata", {})

            print("\n" + "-" * 80)

            print("Résultat :", index)
            print("Rang initial RRF :", chunk.get("initial_rank"))
            print("Rang final :", chunk.get("rerank_rank"))

            print("Source :", metadata.get("source"))
            print("Page :", metadata.get("page"))
            print("Langue :", metadata.get("language"))

            print(
                "Score Cross-Encoder :",
                round(chunk["rerank_score"], 4)
            )

            print(
                "Score RRF :",
                round(chunk.get("rrf_score", 0), 6)
            )

            print("\nContenu :")
            print(chunk.get("content", "")[:500])


# ============================================================
# TEST
# ============================================================

if __name__ == "__main__":

    reranker = Reranker(
        candidate_k=15,
        top_k=10
    )

    questions = [

        "Quels sont les premiers symptômes de la maladie d'Alzheimer ?",

        "Quels sont les facteurs de risque de la démence ?",

        "Quels sont les troubles des fonctions exécutives et comportementales associés à la maladie d'Alzheimer ?",

        "What are the early symptoms of Alzheimer's disease?"

    ]

    for question in questions:

        results = reranker.search(
            question,
            debug=True
        )

        reranker.display_final_results(
            question,
            results
        )

    print("\n===== TESTS DU RERANKER TERMINES =====")
