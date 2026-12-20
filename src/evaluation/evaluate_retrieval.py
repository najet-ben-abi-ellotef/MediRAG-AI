
from pathlib import Path
from src.retrieval.retriever import Retriever
from src.retrieval.reranker import Reranker


# ============================================================
# CONFIGURATION
# ============================================================

K = 5

# Pages considérées comme pertinentes pour chaque question.
# Ces annotations sont provisoires et pourront être améliorées.
TEST_CASES = [
    {
        "question": "Quels sont les premiers symptômes de la maladie d'Alzheimer ?",
        "relevant_pages": {
            ("parcours_de_soins_alzheimer.pdf", 9),
            (
                "reco2clics_maladie_d_alzheimer_et_maladies_apparentees_diagnostic_et_prise_en_charge_2012-01-16_14-17-37_906.pdf",
                11,
            ),
        },
    },
    {
        "question": "Quels sont les facteurs de risque de la démence ?",
        "relevant_pages": {
            ("WHO_Global_Action_Plan_Public_Health_Response_to_Dementia_2017-2025.pdf", 5),
            ("WHO_Global_Action_Plan_Public_Health_Response_to_Dementia_2017-2025.pdf", 13),
        },
    },
    {
        "question": "Quels sont les troubles des fonctions exécutives et comportementales associés à Alzheimer ?",
        "relevant_pages": {
            (
                "reco2clics_maladie_d_alzheimer_et_maladies_apparentees_diagnostic_et_prise_en_charge_2012-01-16_14-17-37_906.pdf",
                11,
            ),
            ("World-Alzheimer-Report-2025.pdf", 18),
            ("World-Alzheimer-Report-2025.pdf", 77),
        },
    },
]


# ============================================================
# NORMALISATION DES METADONNEES
# ============================================================

def get_source(metadata):
    """Récupère le nom du document depuis ses métadonnées."""

    for key in ("source", "filename", "file_name", "source_file"):
        value = metadata.get(key)

        if value:
            return Path(str(value)).name

    return "Source inconnue"


def get_page(metadata):
    """Récupère le numéro de page depuis les métadonnées."""

    for key in ("page", "page_number", "page_num"):
        value = metadata.get(key)

        if value is not None:
            try:
                return int(value)
            except (ValueError, TypeError):
                pass

    return None


def get_page_id(result):
    """Identifie une page par son document et son numéro."""

    metadata = result.get("metadata", {})

    return (
        get_source(metadata),
        get_page(metadata),
    )


# ============================================================
# METRIQUES D'EVALUATION
# ============================================================

def calculate_metrics(results, relevant_pages, k=5):
    """
    Calcule les métriques au niveau des pages.

    Les doublons provenant de plusieurs chunks d'une même page
    ne sont comptés qu'une seule fois.
    """

    retrieved_pages = []
    seen = set()

    for result in results:
        page_id = get_page_id(result)

        if page_id[1] is None or page_id in seen:
            continue

        seen.add(page_id)
        retrieved_pages.append(page_id)

        if len(retrieved_pages) == k:
            break

    relevant_retrieved = [
        page for page in retrieved_pages
        if page in relevant_pages
    ]

    precision = len(relevant_retrieved) / k

    recall = (
        len(relevant_retrieved) / len(relevant_pages)
        if relevant_pages else 0.0
    )

    reciprocal_rank = 0.0

    for rank, page in enumerate(retrieved_pages, start=1):
        if page in relevant_pages:
            reciprocal_rank = 1 / rank
            break

    return {
        "precision": precision,
        "recall": recall,
        "mrr": reciprocal_rank,
        "retrieved_pages": retrieved_pages,
    }


# ============================================================
# AFFICHAGE DES RESULTATS
# ============================================================

def display_results(title, results, relevant_pages):
    print("\n" + "=" * 75)
    print(title)
    print("=" * 75)

    for rank, result in enumerate(results[:K], start=1):
        metadata = result.get("metadata", {})
        source = get_source(metadata)
        page = get_page(metadata)

        score = result.get("rerank_score")

        if score is None:
            score = result.get("similarity", 0.0)
            score_name = "similarity"
        else:
            score_name = "rerank_score"

        page_id = (source, page)
        relevant = page_id in relevant_pages

        print(f"\nRang : {rank}")
        print(f"Source : {source}")
        print(f"Page : {page}")
        print(f"{score_name} : {score:.4f}")
        print(f"Pertinent : {'OUI' if relevant else 'NON'}")


def print_metrics(name, metrics):
    print(f"\n{name}")
    print(f"Precision@{K} : {metrics['precision']:.3f}")
    print(f"Recall@{K}    : {metrics['recall']:.3f}")
    print(f"MRR           : {metrics['mrr']:.3f}")


# ============================================================
# EVALUATION PRINCIPALE
# ============================================================

def main():

    print("\n" + "#" * 75)
    print("EVALUATION DU SYSTEME DE RETRIEVAL - NEUROMIND AI")
    print("#" * 75)

    print("\nInitialisation du Retriever...")
    retriever = Retriever(top_k=K)

    print("\nInitialisation du Reranker...")
    reranker = Reranker(candidate_k=15, top_k=K)

    all_metrics = {
        "Retriever": [],
        "Retriever + Reranker": [],
    }

    for index, test in enumerate(TEST_CASES, start=1):

        question = test["question"]
        relevant_pages = test["relevant_pages"]

        print("\n\n" + "#" * 75)
        print(f"QUESTION {index}/{len(TEST_CASES)}")
        print(question)
        print("#" * 75)

        # ----------------------------------------------------
        # 1. RETRIEVER SEUL
        # ----------------------------------------------------

        print("\nRecherche avec Retriever seul...")
        baseline_results = retriever.search(question)

        baseline_metrics = calculate_metrics(
            baseline_results,
            relevant_pages,
            K,
        )

        display_results(
            "RESULTATS - RETRIEVER SEUL",
            baseline_results,
            relevant_pages,
        )

        print_metrics("METRIQUES - RETRIEVER", baseline_metrics)

        # ----------------------------------------------------
        # 2. RETRIEVER + RERANKER
        # ----------------------------------------------------

        print("\nRecherche avec Retriever + Reranker...")
        reranked_results = reranker.search(question)

        reranked_metrics = calculate_metrics(
            reranked_results,
            relevant_pages,
            K,
        )

        display_results(
            "RESULTATS - RETRIEVER + RERANKER",
            reranked_results,
            relevant_pages,
        )

        print_metrics(
            "METRIQUES - RETRIEVER + RERANKER",
            reranked_metrics,
        )

        all_metrics["Retriever"].append(baseline_metrics)
        all_metrics["Retriever + Reranker"].append(reranked_metrics)

    # ========================================================
    # 3. COMPARAISON GLOBALE
    # ========================================================

    print("\n\n" + "=" * 75)
    print("COMPARAISON GLOBALE")
    print("=" * 75)

    for system, metrics_list in all_metrics.items():

        avg_precision = sum(
            m["precision"] for m in metrics_list
        ) / len(metrics_list)

        avg_recall = sum(
            m["recall"] for m in metrics_list
        ) / len(metrics_list)

        avg_mrr = sum(
            m["mrr"] for m in metrics_list
        ) / len(metrics_list)

        print(f"\n{system}")
        print(f"Precision@{K} moyenne : {avg_precision:.3f}")
        print(f"Recall@{K} moyenne    : {avg_recall:.3f}")
        print(f"MRR moyen             : {avg_mrr:.3f}")

    print("\nEvaluation terminée.")


if __name__ == "__main__":
    main()
