
import json
from pathlib import Path
from collections import Counter

input_file = Path("data/processed/chunks.jsonl")

language_counts = Counter()
document_languages = {}

with input_file.open("r", encoding="utf-8") as file:
    for line in file:
        if not line.strip():
            continue

        chunk = json.loads(line)

        source = chunk["metadata"]["source"]
        language = chunk["metadata"]["language"]

        language_counts[language] += 1

        if source not in document_languages:
            document_languages[source] = Counter()

        document_languages[source][language] += 1


print("===== RÉPARTITION GLOBALE DES LANGUES =====")

for language, count in language_counts.items():
    print(f"{language} : {count} chunks")

print("\n===== LANGUES PAR DOCUMENT =====")

for source, counts in document_languages.items():
    print(f"\nDocument : {source}")

    for language, count in counts.items():
        print(f"  {language} : {count} chunks")
