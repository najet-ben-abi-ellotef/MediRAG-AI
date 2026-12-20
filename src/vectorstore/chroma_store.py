
import chromadb
from pathlib import Path


DB_PATH = Path("chroma_db")
COLLECTION_NAME = "neuromind_documents"


class ChromaStore:

    def __init__(self):
        # Création ou ouverture de la base vectorielle persistante
        self.client = chromadb.PersistentClient(
            path=str(DB_PATH)
        )

        # Création ou récupération de la collection
        self.collection = self.client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"}
        )

        print("Connexion à ChromaDB réussie.")
        print("Collection :", COLLECTION_NAME)

    def add_chunks(self, chunks, embeddings):
        ids = []
        documents = []
        metadatas = []

        for index, chunk in enumerate(chunks):
            metadata = chunk["metadata"]

            # Identifiant unique pour chaque chunk
            chunk_id = (
                f"{metadata['source']}_"
                f"{metadata['page']}_"
                f"{metadata['chunk_index']}_"
                f"{index}"
            )

            ids.append(chunk_id)
            documents.append(chunk["content"])
            metadatas.append(metadata)

        # Stockage des textes, vecteurs et métadonnées
        self.collection.add(
            ids=ids,
            documents=documents,
            embeddings=embeddings.tolist(),
            metadatas=metadatas
        )

        print(f"{len(ids)} chunks indexés dans ChromaDB.")

    def count_vectors(self):
        return self.collection.count()
