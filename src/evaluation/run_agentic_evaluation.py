
"""
Evaluation automatique de l'Agentic RAG NeuroMind AI.

- Lit les 12 questions du CSV du RAG classique.
- Appelle directement ask_agent().
- Mesure la latence.
- Enregistre les réponses et les citations.
"""

import csv
import re
import time
from pathlib import Path
from datetime import datetime

from src.agent.graph import ask_agent


# ============================================================
# 1. CHEMINS
# ============================================================

ROOT_DIR = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    ROOT_DIR
    / "results"
    / "evaluation"
    / "classic_rag_results_20261229_235752.csv"
)

OUTPUT_DIR = ROOT_DIR / "results" / "evaluation"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

OUTPUT_FILE = OUTPUT_DIR / f"agentic_rag_results_{timestamp}.csv"


# ============================================================
# 2. CHARGEMENT DES QUESTIONS
# ============================================================

def load_questions():
    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Fichier introuvable : {INPUT_FILE}"
        )

    with open(INPUT_FILE, "r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file, delimiter=";")
        questions = list(reader)

    if not questions:
        raise ValueError("Aucune question trouvée dans le CSV.")

    for item in questions:
        if not item.get("question", "").strip():
            raise ValueError("Une question est vide dans le CSV.")

    return questions


# ============================================================
# 3. EXTRACTION DES CITATIONS
# ============================================================

def extract_sources(answer):
    citations = re.findall(
        r"\[(D\d+|SQL\d+|W\d+)\]",
        answer,
        flags=re.IGNORECASE
    )

    citations = list(dict.fromkeys(c.upper() for c in citations))

    return citations


# ============================================================
# 4. EXECUTION DE L'EVALUATION
# ============================================================

def main():

    print("=" * 65)
    print("NEUROMIND AI - EVALUATION AGENTIC RAG")
    print("=" * 65)

    questions = load_questions()

    print(f"\nNombre de questions : {len(questions)}")
    print("Initialisation terminée.\n")

    results = []

    for index, item in enumerate(questions, start=1):

        question_id = item.get("id", str(index))
        category = item.get("category", "N/D")
        question = item["question"].strip()

        print("\n" + "=" * 65)
        print(f"QUESTION {index}/{len(questions)} — {category}")
        print(question)
        print("=" * 65)

        start_time = time.perf_counter()

        try:
            answer = ask_agent(question)

            latency = time.perf_counter() - start_time

            if not isinstance(answer, str):
                answer = str(answer)

            citations = extract_sources(answer)

            status = "OK"

            print("\nREPONSE AGENTIC RAG :")
            print(answer)

            print("\nCITATIONS :", citations)
            print(f"LATENCE : {latency:.3f} secondes")

        except Exception as error:

            latency = time.perf_counter() - start_time
            answer = ""
            citations = []
            status = "ERROR"

            print("\nERREUR :", str(error))

        results.append({
            "id": question_id,
            "category": category,
            "question": question,
            "answer": answer,
            "citations": ", ".join(citations),
            "citation_count": len(citations),
            "latency_seconds": round(latency, 3),
            "input_tokens": "N/D",
            "output_tokens": "N/D",
            "status": status
        })

        print(f"Résultat enregistré : {status}")

    # ========================================================
    # 5. SAUVEGARDE CSV
    # ========================================================

    fieldnames = [
        "id",
        "category",
        "question",
        "answer",
        "citations",
        "citation_count",
        "latency_seconds",
        "input_tokens",
        "output_tokens",
        "status"
    ]

    with open(
        OUTPUT_FILE,
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
            delimiter=";"
        )

        writer.writeheader()
        writer.writerows(results)

    # ========================================================
    # 6. BILAN
    # ========================================================

    successful = sum(
        1 for result in results if result["status"] == "OK"
    )

    failed = len(results) - successful

    successful_latencies = [
        result["latency_seconds"]
        for result in results
        if result["status"] == "OK"
    ]

    print("\n" + "=" * 65)
    print("EVALUATION AGENTIC RAG TERMINEE")
    print("=" * 65)

    print(f"Questions totales : {len(results)}")
    print(f"Réussies : {successful}")
    print(f"Erreurs : {failed}")

    if successful_latencies:
        print(
            "Latence moyenne : "
            f"{sum(successful_latencies) / len(successful_latencies):.3f} s"
        )

    print(f"\nFichier enregistré : {OUTPUT_FILE}")

    print("\nLes scores de qualité seront évalués ensuite.")


if __name__ == "__main__":
    main()
