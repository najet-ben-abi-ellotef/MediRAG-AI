
import json
import numpy as np
from pathlib import Path

from src.embeddings.embedding_model import EmbeddingModel
from src.vectorstore.chroma_store import ChromaStore, COLLECTION_NAME


CHUNKS_FILE = Path("data/processed/chunks.jsonl")


def load_chunks():
    """Charger et vérifier les chunks depuis le fichier JSONL."""

    if not CHUNKS_FILE.exists():
        raise FileNotFoundError(
            f"Fichier introuvable : {CHUNKS_FILE}"
        )

    chunks = []

    with CHUNKS_FILE.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            try:
                chunk = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Erreur JSON ligne {line_number}: {error}"
                )

            if not isinstance(chunk, dict):
                raise ValueError(
                    f"Chunk invalide à la ligne {line_number}."
                )

            if not chunk.get("content"):
                raise ValueError(
                    f"Contenu vide à la ligne {line_number}."
                )

            if not isinstance(chunk.get("metadata"), dict):
                raise ValueError(
                    f"Métadonnées invalides ligne {line_number}."
                )

            chunks.append(chunk)

    print("Nombre de chunks chargés :", len(chunks))
    return chunks


def create_embeddings(chunks, embedding_model):
    """Générer les embeddings de tous les chunks."""

    texts = [chunk["content"] for chunk in chunks]

    print("\nGénération des embeddings...")

    embeddings = embedding_model.encode_texts(texts)

    if embeddings.shape[0] != len(chunks):
        raise ValueError(
            "Le nombre d'embeddings ne correspond pas au nombre de chunks."
        )

    if embeddings.shape[1] != embedding_model.dimension:
        raise ValueError(
            "Dimension incorrecte des embeddings."
        )

    if not np.isfinite(embeddings).all():
        raise ValueError(
            "Les embeddings contiennent des valeurs invalides."
        )

    print("Shape des embeddings :", embeddings.shape)

    return embeddings


def rebuild_collection(vector_store):
    """Supprimer l'ancienne collection et en créer une nouvelle."""

    print("\nReconstruction de la collection ChromaDB...")

    try:
        vector_store.client.delete_collection(
            name=COLLECTION_NAME
        )
        print("Ancienne collection supprimée.")

    except Exception as error:
        print("Aucune ancienne collection à supprimer :", error)

    vector_store.collection = vector_store.client.create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"}
    )

    print("Nouvelle collection créée :", COLLECTION_NAME)


def index_chunks(chunks, embeddings, vector_store):
    """Stocker les textes, embeddings et métadonnées."""

    ids = []
    documents = []
    metadatas = []

    for index, chunk in enumerate(chunks):
        metadata = chunk["metadata"]

        source = metadata.get("source", "unknown")
        page = metadata.get("page", 0)
        chunk_index = metadata.get("chunk_index", index)

        chunk_id = (
            f"{source}_{page}_{chunk_index}_{index}"
        )

        ids.append(chunk_id)
        documents.append(chunk["content"])
        metadatas.append(metadata)

    print("\nStockage dans ChromaDB...")

    vector_store.collection.add(
        ids=ids,
        documents=documents,
        embeddings=embeddings.tolist(),
        metadatas=metadatas
    )

    print(f"{len(ids)} chunks ajoutés.")


def main():

    print("\n======================================")
    print("       INDEXATION NEUROMIND AI")
    print("======================================")

    # 1. Charger les chunks
    chunks = load_chunks()

    if not chunks:
        raise ValueError("Aucun chunk à indexer.")

    # 2. Charger le modèle d'embedding
    embedding_model = EmbeddingModel()

    # 3. Générer les embeddings avant de toucher à l'ancienne base
    embeddings = create_embeddings(
        chunks,
        embedding_model
    )

    # 4. Initialiser ChromaDB
    vector_store = ChromaStore()

    old_count = vector_store.count_vectors()

    print("\nAncien nombre de vecteurs :", old_count)
    print("Nouveau nombre de chunks :", len(chunks))

    # 5. Reconstruire la collection
    rebuild_collection(vector_store)

    # 6. Indexer les nouveaux chunks
    index_chunks(
        chunks,
        embeddings,
        vector_store
    )

    # 7. Vérifier le résultat
    total = vector_store.count_vectors()

    print("\n======================================")
    print("       BILAN DE L'INDEXATION")
    print("======================================")

    print("Chunks chargés :", len(chunks))
    print("Vecteurs indexés :", total)
    print("Dimension :", embedding_model.dimension)

    if total == len(chunks):
        print("\nSTATUT : INDEXATION RÉUSSIE")
    else:
        raise RuntimeError(
            f"Indexation incomplète : {total}/{len(chunks)} vecteurs."
        )


if __name__ == "__main__":
    main()
