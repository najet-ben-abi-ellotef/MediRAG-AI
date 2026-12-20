
import re

from rank_bm25 import BM25Okapi
from src.vectorstore.chroma_store import ChromaStore


class BM25Retriever:

    def __init__(self, top_k=15):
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
            raise ValueError("Aucun document trouvé dans ChromaDB.")

        # Tokenisation des documents
        self.tokenized_documents = [
            self.tokenize(text)
            for text in self.texts
        ]

        # Construction de l'index BM25
        self.bm25 = BM25Okapi(self.tokenized_documents)

        print("Index BM25 construit avec succès.")
        print(f"Nombre de documents indexés : {len(self.texts)}")

    @staticmethod
    def tokenize(text):
        """
        Transforme un texte en liste de mots.
        Compatible avec les caractères français et anglais.
        """
        return re.findall(
            r"[^\W_]+",
            text.lower(),
            flags=re.UNICODE
        )

    def search(self, question):
        """
        Recherche les chunks les plus pertinents avec BM25.
        """

        if not question or not question.strip():
            return []

        query_tokens = self.tokenize(question)

        if not query_tokens:
            return []

        scores = self.bm25.get_scores(query_tokens)

        # Classement des documents par score décroissant
        ranked_indices = sorted(
            range(len(scores)),
            key=lambda i: scores[i],
            reverse=True
        )

        results = []

        for rank, index in enumerate(ranked_indices[:self.top_k], start=1):

            results.append({
                "content": self.texts[index],
                "metadata": self.metadatas[index] or {},
                "bm25_score": float(scores[index]),
                "bm25_rank": rank,
                "id": self.ids[index]
            })

        return results
