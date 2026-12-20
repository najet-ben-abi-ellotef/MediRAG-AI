
import json
from pathlib import Path

CHUNKS_FILE = Path("data/processed/chunks.jsonl")

with CHUNKS_FILE.open("r", encoding="utf-8") as file:
    chunks = [json.loads(line) for line in file if line.strip()]

print("===== VALIDATION DES CHUNKS =====")
print("Nombre total :", len(chunks))

print("\n===== EXEMPLES DE CHUNKS =====")

for index in [0, 10, 100, 500, 1000]:
    if index < len(chunks):
        chunk = chunks[index]
        metadata = chunk["metadata"]

        print(f"\n--- CHUNK {index} ---")
        print("Source :", metadata.get("source"))
        print("Page :", metadata.get("page"))
        print("Chunk index :", metadata.get("chunk_index"))
        print("Langue :", metadata.get("language"))
        print("Type de page :", metadata.get("page_type"))
        print("Taille :", len(chunk["content"]))
        print("Contenu :")
        print(chunk["content"][:500])

print("\n===== STATISTIQUES =====")

lengths = [len(chunk["content"]) for chunk in chunks]

if lengths:
    print("Taille minimale :", min(lengths))
    print("Taille maximale :", max(lengths))
    print("Taille moyenne :", round(sum(lengths) / len(lengths), 2))

print("\nValidation terminée.")

print("\n===== CHUNKS COURTS (MOINS DE 100 CARACTÈRES) =====")

short_chunks = [
    (index, chunk)
    for index, chunk in enumerate(chunks)
    if len(chunk["content"].strip()) < 100
]

print("Nombre de chunks courts :", len(short_chunks))

for index, chunk in short_chunks:
    metadata = chunk["metadata"]

    print(f"\n--- CHUNK {index} ---")
    print("Source :", metadata.get("source"))
    print("Page :", metadata.get("page"))
    print("Chunk index :", metadata.get("chunk_index"))
    print("Langue :", metadata.get("language"))
    print("Type de page :", metadata.get("page_type"))
    print("Taille :", len(chunk["content"]))
    print("Contenu :", repr(chunk["content"]))
