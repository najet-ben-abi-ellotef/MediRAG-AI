"""Évaluation initiale du RAG classique NeuroMind AI.

Exécuter depuis la racine du projet :
    python -m src.evaluation.run_classic_evaluation

Le script teste les 12 questions de la grille, mesure la latence totale,
collecte les tokens Ollama lorsqu'ils sont renvoyés et sauvegarde les réponses
sans modifier les composants existants du projet.
"""

import csv
import time
from datetime import datetime
from pathlib import Path

import ollama

from src.evaluation.classic_rag import ClassicRAG


QUESTIONS = [
    (1, "PDF", "Quels sont les facteurs de risque modifiables de la démence selon les documents ?"),
    (2, "PDF", "Quels sont les facteurs protecteurs contre le déclin cognitif et la démence mentionnés dans les documents ?"),
    (3, "PDF", "Quelles recommandations de l’OMS concernent la stimulation et l’entraînement cognitifs ?"),
    (4, "PDF", "Quelles recommandations de l’OMS concernent l’activité physique pour les adultes ayant une cognition normale ou un trouble cognitif léger ?"),
    (5, "PDF", "Quelles recommandations sont mentionnées concernant le tabac et la consommation d’alcool ?"),
    (6, "PDF", "Que recommandent les documents concernant la prise en charge du diabète et de l’hypertension ?"),
    (7, "PDF", "Quelles mesures liées à la pollution de l’air sont mentionnées pour réduire le risque de déclin cognitif ou de démence ?"),
    (8, "SQL", "Combien de documents sont enregistrés dans la base de données ?"),
    (9, "SQL", "Quels sont les noms des documents enregistrés dans la base de données ?"),
    (10, "SQL", "Combien de faits médicaux sont associés à chaque document ?"),
    (11, "HYBRIDE", "Quels documents de la base traitent de la prévention de la démence et quels facteurs de risque y sont décrits ?"),
    (12, "HYBRIDE", "Comparez les recommandations de prévention du plan mondial OMS 2017–2025 avec celles des lignes directrices OMS 2026."),
]


def instrument_generator(generator):
    """Capture les compteurs Ollama sans modifier llm_generator.py."""
    generator.last_usage = {"input_tokens": None, "output_tokens": None, "called": False}

    def measured_generate(question, context):
        generator.last_usage = {"input_tokens": None, "output_tokens": None, "called": True}
        language = generator.detect_question_language(question)
        prompt = generator.prompt_template.build_prompt(
            question=question,
            context=context,
            language=language,
        )
        response = generator.client.chat(
            model=generator.model,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You must follow the language, documentary fidelity "
                        "and citation instructions in the user prompt."
                    ),
                },
                {"role": "user", "content": prompt},
            ],
            options={"temperature": 0.1},
        )
        generator.last_usage = {
            "input_tokens": response.get("prompt_eval_count"),
            "output_tokens": response.get("eval_count"),
            "called": True,
        }
        return response.get("message", {}).get("content", "").strip()

    generator.generate = measured_generate


def main():
    print("\n===== ÉVALUATION DU RAG CLASSIQUE : 12 QUESTIONS =====")
    rag = ClassicRAG(top_k=15, similarity_threshold=0.30, max_chunks=5)
    instrument_generator(rag.generator)

    output_dir = Path("results") / "evaluation"
    output_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_file = output_dir / f"classic_rag_results_{stamp}.csv"

    fields = [
        "id", "category", "question", "answer", "sources",
        "retrieved_count", "selected_count", "latency_seconds",
        "input_tokens", "output_tokens", "llm_calls", "status",
    ]

    with output_file.open("w", newline="", encoding="utf-8-sig") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=fields, delimiter=";")
        writer.writeheader()

        for question_id, category, question in QUESTIONS:
            print("\n" + "#" * 78)
            print(f"QUESTION {question_id}/12 — {category}")
            print(question)
            rag.generator.last_usage = {"input_tokens": None, "output_tokens": None, "called": False}
            start = time.perf_counter()
            try:
                result = rag.answer_question(question)
                latency = round(time.perf_counter() - start, 3)
                usage = rag.generator.last_usage
                sources = result.get("sources", [])
                source_text = " | ".join(
                    f"{s.get('source', 'Inconnue')} (p. {s.get('page', '?')})"
                    for s in sources
                )
                row = {
                    "id": question_id,
                    "category": category,
                    "question": question,
                    "answer": result.get("answer", ""),
                    "sources": source_text,
                    "retrieved_count": result.get("retrieved_count", 0),
                    "selected_count": result.get("selected_count", 0),
                    "latency_seconds": latency,
                    "input_tokens": usage.get("input_tokens"),
                    "output_tokens": usage.get("output_tokens"),
                    "llm_calls": 1 if usage.get("called") else 0,
                    "status": "OK",
                }
            except Exception as exc:
                latency = round(time.perf_counter() - start, 3)
                row = {
                    "id": question_id,
                    "category": category,
                    "question": question,
                    "answer": "",
                    "sources": "",
                    "retrieved_count": 0,
                    "selected_count": 0,
                    "latency_seconds": latency,
                    "input_tokens": "N/D",
                    "output_tokens": "N/D",
                    "llm_calls": 0,
                    "status": f"ERREUR: {type(exc).__name__}: {exc}",
                }
                print("ERREUR POUR CETTE QUESTION :", exc)

            writer.writerow(row)
            csvfile.flush()
            print(f"Latence : {row['latency_seconds']} s")
            print(f"Tokens entrée/sortie : {row['input_tokens']} / {row['output_tokens']}")
            print(f"Résultat enregistré : {row['status']}")

    print("\n===== ÉVALUATION TERMINÉE =====")
    print(f"Fichier des résultats : {output_file.resolve()}")
    print("Les notes exactitude, pertinence, citations et hallucinations restent à évaluer manuellement.")


if __name__ == "__main__":
    main()
