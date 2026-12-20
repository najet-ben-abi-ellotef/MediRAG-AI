import json
from pathlib import Path
from src.processing.preprocessing import detect_language

input_file = Path("data/processed/chunks.jsonl")

with input_file.open("r", encoding="utf-8") as file:
    chunks = [json.loads(line) for line in file if line.strip()]

print("===== DÉTECTION DES LANGUES =====")

for chunk in chunks[:10]:
    text = chunk["content"]
    language = detect_language(text)

    print(
        f"Page {chunk['metadata']['page']} | "
        f"Langue détectée : {language}"
    )