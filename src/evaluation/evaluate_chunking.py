
"""
NeuroMind AI
Évaluation comparative des configurations de chunking.

Objectif :
Comparer la pertinence des chunks retrouvés
pour les mêmes questions en français et en anglais.
"""

import json
from pathlib import Path

from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity


# ==================================================
# 1. CONFIGURATION
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

PROCESSED_FOLDER = PROJECT_ROOT / "data" / "processed"

MODEL_NAME = "paraphrase-multilingual-MiniLM-L12-v2"

CONFIGURATIONS = [
    "500_100",
    "500_200",
    "700_100",
    "1000_150"
]

TOP_K = 3


# ==================================================
# 2. QUESTIONS DE TEST
# ==================================================

QUESTIONS = [
    {
        "id": "Q1",
        "question": "Quels sont les facteurs de risque de la démence ?",
        "language": "fr"
    },
    {
        "id": "Q2",
        "question": "Quels sont les symptômes de la maladie d'Alzheimer ?",
        "language": "fr"
    },
    {
        "id": "Q3",
        "question": "What are the benefits of rehabilitation for people with dementia?",
        "language": "en"
    },
    {
        "id": "Q4",
        "question": "How can dementia risk be reduced?",
        "language": "en"
    },
    {
        "id": "Q5",
        "question": "What support do caregivers need?",
        "language": "en"
    }
]


# ==================================================
# 3. CHARGEMENT DES CHUNKS
# ==================================================

def load_chunks(config):

    file_path = (
        PROCESSED_FOLDER
        / f"chunks_{config}.jsonl"
    )

    if not file_path.exists():
        raise FileNotFoundError(
            f"Fichier introuvable : {file_path}"
        )

    chunks = []

    with file_path.open(encoding="utf-8") as file:

        for line in file:
            chunks.append(json.loads(line))

    return chunks


# ==================================================
# 4. RECHERCHE SÉMANTIQUE
# ==================================================

def search_chunks(model, question, chunks):

    contents = [
        chunk["content"]
        for chunk in chunks
    ]

    question_embedding = model.encode(
        [question],
        normalize_embeddings=True
    )

    chunk_embeddings = model.encode(
        contents,
        normalize_embeddings=True,
        show_progress_bar=False
    )

    scores = cosine_similarity(
        question_embedding,
        chunk_embeddings
    )[0]

    top_indices = scores.argsort()[::-1][:TOP_K]

    results = []

    for index in top_indices:

        results.append({
            "score": float(scores[index]),
            "content": chunks[index]["content"],
            "metadata": chunks[index]["metadata"]
        })

    return results


# ==================================================
# 5. ÉVALUATION
# ==================================================

def evaluate_chunking():

    print("\n" + "=" * 65)
    print("       NEUROMIND AI - CHUNKING EVALUATION")
    print("=" * 65)

    print("\nChargement du modèle...")

    model = SentenceTransformer(MODEL_NAME)

    print("Modèle chargé !")

    for config in CONFIGURATIONS:

        print("\n" + "=" * 65)
        print(f"CONFIGURATION : {config.replace('_', '/')}")

        chunks = load_chunks(config)

        print(f"Nombre de chunks : {len(chunks)}")

        for item in QUESTIONS:

            question = item["question"]

            print("\n" + "-" * 65)
            print(f"{item['id']} ({item['language'].upper()})")
            print(f"Question : {question}")

            results = search_chunks(
                model,
                question,
                chunks
            )

            for rank, result in enumerate(results, start=1):

                print(f"\nRésultat {rank}")
                print(f"Score : {result['score']:.4f}")
                print(f"Source : {result['metadata']['source']}")
                print(f"Page : {result['metadata']['page']}")
                print(f"Contenu : {result['content'][:700]}")

    print("\n" + "=" * 65)
    print("ÉVALUATION TERMINÉE")
    print("=" * 65)


if __name__ == "__main__":
    evaluate_chunking()
