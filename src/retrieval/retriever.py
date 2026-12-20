from src.embeddings.embedding_model import EmbeddingModel
from src.vectorstore.chroma_store import ChromaStore


class Retriever:

    def __init__(
        self,
        top_k=15,
        similarity_threshold=0.30
    ):

        if not isinstance(top_k, int) or top_k <= 0:
            raise ValueError(
                "top_k doit être un entier supérieur à zéro."
            )

        if not 0 <= similarity_threshold <= 1:
            raise ValueError(
                "Le seuil doit être compris entre 0 et 1."
            )

        print("\n===== INITIALISATION DU RETRIEVER =====")

        # Modèle multilingue d'embedding
        self.embedding_model = EmbeddingModel()

        # Connexion à ChromaDB
        self.vector_store = ChromaStore()

        self.top_k = top_k
        self.similarity_threshold = similarity_threshold

        # Vérification de la collection
        count = self.vector_store.count_vectors()

        if count == 0:
            raise ValueError(
                "La collection ChromaDB est vide. "
                "Veuillez effectuer l'indexation."
            )

        print("Retriever initialisé avec succès.")
        print("Nombre de vecteurs :", count)
        print("Top K :", self.top_k)
        print(
            "Seuil de similarité :",
            self.similarity_threshold
        )

    # ========================================================
    # RECHERCHE SEMANTIQUE
    # ========================================================

    def search(self, question):

        if not isinstance(question, str) or not question.strip():
            raise ValueError("La question ne peut pas être vide.")

        # 1. Transformer la question en embedding
        query_embedding = self.embedding_model.encode_query(
            question.strip()
        )

        # 2. Déterminer le nombre de résultats
        collection_count = self.vector_store.count_vectors()

        n_results = min(
            self.top_k,
            collection_count
        )

        # 3. Recherche dans ChromaDB
        results = self.vector_store.collection.query(
            query_embeddings=[
                query_embedding.tolist()
            ],
            n_results=n_results,
            include=[
                "documents",
                "metadatas",
                "distances"
            ]
        )

        retrieved_chunks = []

        documents = results["documents"][0] or []
        metadatas = results["metadatas"][0] or []
        distances = results["distances"][0] or []

        # 4. Récupération des passages
        for document, metadata, distance in zip(
            documents,
            metadatas,
            distances
        ):

            # Ignorer les documents vides
            if not isinstance(document, str) or not document.strip():
                continue

            distance = float(distance)

            # Distance cosine ChromaDB :
            # similarité = 1 - distance
            similarity = 1.0 - distance

            chunk = {
                "content": document.strip(),
                "metadata": metadata or {},
                "distance": distance,
                "similarity": similarity
            }

            retrieved_chunks.append(chunk)

        # 5. Classement par similarité décroissante
        retrieved_chunks.sort(
            key=lambda chunk: chunk["similarity"],
            reverse=True
        )

        return retrieved_chunks

    # ========================================================
    # RECHERCHE AVEC FILTRAGE PAR SIMILARITE
    # ========================================================

    def search_relevant(self, question):

        results = self.search(question)

        relevant_results = [
            chunk
            for chunk in results
            if chunk["similarity"] >= self.similarity_threshold
        ]

        return relevant_results

    # ========================================================
    # AFFICHAGE DES RESULTATS
    # ========================================================

    @staticmethod
    def display_results(question, results):

        print("\n" + "=" * 75)
        print("QUESTION :", question)
        print("=" * 75)

        print("Nombre de résultats :", len(results))

        if not results:
            print("Aucun résultat trouvé.")
            return

        for index, chunk in enumerate(results, start=1):

            metadata = chunk.get("metadata", {})

            print("\n" + "-" * 60)
            print(f"RÉSULTAT {index}")
            print("-" * 60)

            print(
                "Source :",
                metadata.get("source", "Inconnue")
            )

            print(
                "Page :",
                metadata.get("page", "Inconnue")
            )

            print(
                "Langue :",
                metadata.get("language", "Inconnue")
            )

            print(
                "Distance :",
                round(chunk["distance"], 4)
            )

            print(
                "Similarité :",
                round(chunk["similarity"], 4)
            )

            print("\nContenu :")
            print(chunk["content"][:500])


# ============================================================
# TEST DU RETRIEVER
# ============================================================

if __name__ == "__main__":

    retriever = Retriever(
        top_k=15,
        similarity_threshold=0.30
    )

    question = (
        "Quels sont les premiers symptômes "
        "de la maladie d'Alzheimer ?"
    )

    # --------------------------------------------------------
    # 1. TOUS LES RESULTATS
    # --------------------------------------------------------

    print("\n===== 1. TOUS LES RESULTATS =====")

    results = retriever.search(question)

    retriever.display_results(
        question,
        results
    )

    # --------------------------------------------------------
    # 2. RESULTATS FILTRES
    # --------------------------------------------------------

    print("\n===== 2. RESULTATS FILTRES =====")

    relevant_results = retriever.search_relevant(
        question
    )

    retriever.display_results(
        question,
        relevant_results
    )

    # --------------------------------------------------------
    # 3. STATISTIQUES
    # --------------------------------------------------------

    print("\n===== STATISTIQUES =====")

    print(
        "Passages récupérés :",
        len(results)
    )

    print(
        "Passages conservés :",
        len(relevant_results)
    )

    print(
        "Seuil appliqué :",
        retriever.similarity_threshold
    )

    print("\n===== TEST TERMINE =====")
