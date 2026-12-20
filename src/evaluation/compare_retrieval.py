
from src.retrieval.retriever import Retriever
from src.retrieval.reranker import Reranker


def evaluate_question(question, retriever, reranker):

    print("\n" + "=" * 90)
    print("QUESTION :", question)
    print("=" * 90)

    # Méthode A : Retriever seul
    print("\n[1] RETRIEVER SEUL")

    retrieval_results = retriever.search(question)

    # Méthode B : Retriever + Reranker
    print("\n[2] RETRIEVER + RERANKER")

    reranked_results = reranker.search(question)

    # Comparaison
    print("\n[3] COMPARAISON DES RESULTATS")

    print("\nRETRIEVER :")

    for index, chunk in enumerate(retrieval_results, start=1):

        metadata = chunk["metadata"]

        print(
            f"{index}. {metadata.get('source')} "
            f"| Page {metadata.get('page')} "
            f"| Similarité : {chunk['similarity']:.4f}"
        )

    print("\nRERANKER :")

    for index, chunk in enumerate(reranked_results, start=1):

        metadata = chunk["metadata"]

        print(
            f"{index}. {metadata.get('source')} "
            f"| Page {metadata.get('page')} "
            f"| Score Cross-Encoder : {chunk['rerank_score']:.4f}"
        )


if __name__ == "__main__":

    print("\n===== COMPARAISON RETRIEVER / RERANKER =====")

    retriever = Retriever(top_k=5)

    reranker = Reranker(
        candidate_k=15,
        top_k=5
    )

    questions = [
        "Quels sont les premiers symptômes de la maladie d'Alzheimer ?",
        "Quels sont les facteurs de risque de la démence ?",
        "Quels sont les troubles des fonctions exécutives et comportementales associés à la maladie d'Alzheimer ?",
        "What are the early symptoms of Alzheimer's disease?"
    ]

    for question in questions:

        evaluate_question(
            question,
            retriever,
            reranker
        )

    print("\n===== FIN DE LA COMPARAISON =====")
