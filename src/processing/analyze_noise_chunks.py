
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CHUNKS_FILE = PROJECT_ROOT / "data" / "processed" / "chunks_700_100.jsonl"

def analyze_chunks():
    with CHUNKS_FILE.open("r", encoding="utf-8") as file:
        chunks = [json.loads(line) for line in file]

    print(f"Nombre total de chunks : {len(chunks)}")

    print("\n===== CHUNKS DES PREMIÈRES PAGES =====")

    for chunk in chunks:
        page = chunk["metadata"].get("page")
        if page in (1, 2, 3):
            print("\n------------------------------")
            print("Source :", chunk["metadata"].get("source"))
            print("Page :", page)
            print("Contenu :", chunk["content"][:500])

    print("\n===== CHUNKS CONTENANT DES INDICES DE BIBLIOGRAPHIE =====")

    keywords = [
        "references",
        "bibliography",
        "références",
        "bibliographie"
    ]

    count = 0

    for chunk in chunks:
        content = chunk["content"].lower()

        if any(keyword in content for keyword in keywords):
            count += 1
            print("\n------------------------------")
            print("Source :", chunk["metadata"].get("source"))
            print("Page :", chunk["metadata"].get("page"))
            print("Contenu :", chunk["content"][:500])

    print(f"\nNombre de chunks à examiner : {count}")

if __name__ == "__main__":
    analyze_chunks()
