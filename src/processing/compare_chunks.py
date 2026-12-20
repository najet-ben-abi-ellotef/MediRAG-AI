
"""
NeuroMind AI
Comparaison de différentes configurations de chunking.
"""

import json
from pathlib import Path
from collections import Counter

from src.ingestion.pdf_loader import extract_pdf_info
from src.processing.preprocessing import split_into_chunks


# ==================================================
# 1. CONFIGURATION
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DOCUMENTS_FOLDER = PROJECT_ROOT / "data" / "documents"

CONFIGURATIONS = [
    {"chunk_size": 500, "overlap": 100},
    {"chunk_size": 500, "overlap": 200},
    {"chunk_size": 700, "overlap": 100},
    {"chunk_size": 1000, "overlap": 150},
]


# ==================================================
# 2. COMPARAISON
# ==================================================

def compare_chunk_configurations():

    pdf_files = sorted(DOCUMENTS_FOLDER.glob("*.pdf"))

    if not pdf_files:
        print("Aucun PDF trouvé.")
        return

    print("\n===== COMPARAISON DES CHUNKS =====")
    print(f"PDF détectés : {len(pdf_files)}")

    # Extraire chaque PDF une seule fois.
    all_pages = []

    for pdf_path in pdf_files:

        result = extract_pdf_info(pdf_path)

        if result["status"] != "success":
            print(f"Erreur : {pdf_path.name}")
            continue

        all_pages.extend(result["extracted_pages"])

    if not all_pages:
        print("Aucune page exploitable.")
        return

    # Tester chaque configuration.
    for config in CONFIGURATIONS:

        chunk_size = config["chunk_size"]
        overlap = config["overlap"]

        all_chunks = []

        for page in all_pages:

            chunks = split_into_chunks(
                page["content"],
                chunk_size=chunk_size,
                overlap=overlap
            )

            for index, content in enumerate(chunks, start=1):

                all_chunks.append({
                    "content": content,
                    "metadata": page["metadata"]
                })

        lengths = [
            len(chunk["content"])
            for chunk in all_chunks
        ]

        print("\n" + "-" * 55)
        print(f"Configuration : {chunk_size}/{overlap}")
        print(f"Nombre de chunks : {len(all_chunks)}")
        print(f"Longueur moyenne : {sum(lengths) / len(lengths):.1f}")
        print(f"Chunk le plus court : {min(lengths)}")
        print(f"Chunk le plus long : {max(lengths)}")

        # Sauvegarder les résultats séparément.
        output_file = (
            PROJECT_ROOT
            / "data"
            / "processed"
            / f"chunks_{chunk_size}_{overlap}.jsonl"
        )

        output_file.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        with output_file.open("w", encoding="utf-8") as file:

            for chunk in all_chunks:
                file.write(
                    json.dumps(chunk, ensure_ascii=False) + "\n"
                )

        print(f"Fichier : {output_file}")

    print("\nComparaison terminée !")


if __name__ == "__main__":
    compare_chunk_configurations()
