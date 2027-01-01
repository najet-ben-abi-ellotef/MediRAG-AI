
import chromadb
from pathlib import Path


# ============================================================
# CONFIGURATION
# ============================================================

DB_PATH = Path("chroma_db")
COLLECTION_NAME = "neuromind_documents"
DISTANCE_METRIC = "cosine"


class ChromaStore:

    def __init__(self):

        # 1. Création ou ouverture de la base vectorielle
        self.client = chromadb.PersistentClient(
            path=str(DB_PATH)
        )

        # 2. Création ou récupération de la collection
        self.collection = self.client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": DISTANCE_METRIC}
        )

        # 3. Informations sur la collection
        print("\n===== CHROMADB INITIALISÉ =====")

        print("Collection :", COLLECTION_NAME)
        print("Métadonnées :", self.collection.metadata)

        actual_metric = (
            self.collection.metadata or {}
        ).get("hnsw:space", "l2")

        print("Métrique de distance :", actual_metric)

        if actual_metric != DISTANCE_METRIC:
            raise ValueError(
                f"Métrique incorrecte : {actual_metric}. "
                f"Métrique attendue : {DISTANCE_METRIC}. "
                "Une collection existante ne change pas "
                "automatiquement de métrique."
            )

        print("Nombre de vecteurs :", self.count_vectors())
        print("Connexion à ChromaDB réussie.")

    # ========================================================
    # AJOUT DES CHUNKS
    # ========================================================

    def add_chunks(self, chunks, embeddings):

        if not chunks:
            raise ValueError("Aucun chunk à indexer.")

        if len(chunks) != len(embeddings):
            raise ValueError(
                "Le nombre de chunks ne correspond pas "
                "au nombre d'embeddings."
            )

        ids = []
        documents = []
        metadatas = []

        for index, chunk in enumerate(chunks):

            content = chunk.get("content", "").strip()
            metadata = chunk.get("metadata", {})

            if not content:
                raise ValueError(
                    f"Le chunk {index} est vide."
                )

            chunk_id = (
                f"{metadata['source']}_"
                f"{metadata['page']}_"
                f"{metadata['chunk_index']}_"
                f"{index}"
            )

            ids.append(chunk_id)
            documents.append(content)
            metadatas.append(metadata)

        # Stockage des textes, vecteurs et métadonnées
        self.collection.add(
            ids=ids,
            documents=documents,
            embeddings=embeddings.tolist(),
            metadatas=metadatas
        )

        print(
            f"{len(ids)} chunks indexés dans ChromaDB."
        )

    # ========================================================
    # NOMBRE DE VECTEURS
    # ========================================================

    def count_vectors(self):

        return self.collection.count()


# ============================================================
# TEST
# ============================================================

if __name__ == "__main__":

    store = ChromaStore()

    print("\n===== TEST CHROMADB =====")
    print("Collection :", COLLECTION_NAME)
    print("Métrique :", store.collection.metadata.get("hnsw:space"))
    print("Nombre de vecteurs :", store.count_vectors())

    print("\n===== TEST TERMINÉ =====")
