
import re

from rank_bm25 import BM25Okapi
from src.vectorstore.chroma_store import ChromaStore


class BM25Retriever:

    def __init__(self, top_k=15):

        if not isinstance(top_k, int) or top_k <= 0:
            raise ValueError(
                "top_k doit être un entier supérieur à zéro."
            )

        self.top_k = top_k

        # Connexion à la base ChromaDB existante
        self.vector_store = ChromaStore()
        self.collection = self.vector_store.collection

        # Récupération des documents et métadonnées
        self.documents = self.collection.get(
            include=["documents", "metadatas"]
        )

        self.texts = self.documents.get("documents") or []
        self.metadatas = self.documents.get("metadatas") or []
        self.ids = self.documents.get("ids") or []

        if not self.texts:
            raise ValueError(
                "Aucun document trouvé dans ChromaDB."
            )

        # Tokenisation des documents
        self.tokenized_documents = [
            self.tokenize(text)
            for text in self.texts
        ]

        # Construction de l'index BM25
        self.bm25 = BM25Okapi(self.tokenized_documents)

        print("\n===== INITIALISATION BM25 =====")
        print("Index BM25 construit avec succès.")
        print("Nombre de documents indexés :", len(self.texts))
        print("Top K :", self.top_k)

    # ========================================================
    # TOKENISATION
    # ========================================================

    @staticmethod
    def tokenize(text):
        """
        Transforme un texte en liste de mots.
        Compatible avec les caractères français et anglais.
        """

        if not isinstance(text, str) or not text.strip():
            return []

        return re.findall(
            r"[^\W_]+",
            text.lower(),
            flags=re.UNICODE
        )

    # ========================================================
    # RECHERCHE BM25
    # ========================================================

    def search(self, question):
        """
        Recherche les chunks les plus pertinents avec BM25.
        Les passages ayant un score nul ou négatif sont exclus.
        """

        if not isinstance(question, str) or not question.strip():
            return []

        query_tokens = self.tokenize(question)

        if not query_tokens:
            return []

        # Calcul des scores BM25
        scores = self.bm25.get_scores(query_tokens)

        # Classement par score décroissant
        ranked_indices = sorted(
            range(len(scores)),
            key=lambda i: scores[i],
            reverse=True
        )

        results = []

        for index in ranked_indices:

            score = float(scores[index])

            # Ignorer les passages sans correspondance positive
            if score <= 0:
                continue

            results.append({
                "content": self.texts[index],
                "metadata": self.metadatas[index] or {},
                "bm25_score": score,
                "bm25_rank": len(results) + 1,
                "id": self.ids[index]
            })

            # Arrêter dès que le nombre demandé est atteint
            if len(results) >= self.top_k:
                break

        return results


# ============================================================
# TEST
# ============================================================

if __name__ == "__main__":

    retriever = BM25Retriever(top_k=15)

    questions = [
        "Quels sont les premiers symptômes de la maladie d'Alzheimer ?",
        "Quels sont les facteurs de risque modifiables de la démence ?",
        "What are the risk factors for dementia?"
    ]

    for question in questions:

        print("\n" + "=" * 75)
        print("QUESTION :", question)
        print("=" * 75)

        results = retriever.search(question)

        print("Nombre de résultats :", len(results))

        for index, result in enumerate(results, start=1):

            metadata = result["metadata"]

            print("\nRésultat :", index)
            print("Source :", metadata.get("source"))
            print("Page :", metadata.get("page"))
            print("Langue :", metadata.get("language"))
            print(
                "Score BM25 :",
                round(result["bm25_score"], 4)
            )
            print("Contenu :", result["content"][:300])

    print("\n===== TEST BM25 TERMINÉ =====")
