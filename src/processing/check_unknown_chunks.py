
import json
from pathlib import Path

input_file = Path("data/processed/chunks.jsonl")

with input_file.open("r", encoding="utf-8") as file:
    for line in file:
        if not line.strip():
            continue

        chunk = json.loads(line)

        if chunk["metadata"]["language"] == "unknown":
            print("===== CHUNK INCONNU =====")
            print("Source :", chunk["metadata"]["source"])
            print("Page :", chunk["metadata"]["page"])
            print("Contenu :")
            print(chunk["content"])
