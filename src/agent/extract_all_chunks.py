
"""
Extraction progressive de connaissances pour NeuroMind AI.

- Traite les chunks par lots.
- Sauvegarde chaque chunk réussi dans un fichier JSONL.
- Reprend automatiquement après interruption.
- Génère un rapport global pour revue humaine.
- N'effectue aucune insertion SQL.
"""

import json
import sys
from pathlib import Path
from collections import defaultdict


# ============================================================
# 1. CHEMINS ET CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

sys.path.insert(0, str(PROJECT_ROOT))

from src.agent.extract_knowledge import (
    load_chunks,
    extract_knowledge,
    normalize_name,
)


PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

CHECKPOINT_PATH = PROCESSED_DIR / "knowledge_extraction_checkpoint.jsonl"
ERROR_PATH = PROCESSED_DIR / "knowledge_extraction_errors.jsonl"
REPORT_PATH = PROCESSED_DIR / "knowledge_extraction_all_review.json"

# Première exécution : 10 chunks maximum.
# Ensuite : passer à 50, puis à None pour tous les chunks restants.
MAX_CHUNKS_PER_RUN = 10


# ============================================================
# 2. CHARGEMENT DU CHECKPOINT
# ============================================================

def load_checkpoint():
    """Charge les résultats déjà sauvegardés."""

    processed = {}

    if not CHECKPOINT_PATH.exists():
        return processed

    with CHECKPOINT_PATH.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            try:
                record = json.loads(line)
                index = record["chunk_index"]
                result = record["result"]

                processed[index] = result

            except (json.JSONDecodeError, KeyError) as error:
                raise ValueError(
                    f"Checkpoint invalide à la ligne {line_number}."
                ) from error

    return processed


# ============================================================
# 3. SAUVEGARDE D'UN CHUNK
# ============================================================

def save_checkpoint(chunk_index, result):
    """Ajoute immédiatement le résultat au checkpoint."""

    record = {
        "chunk_index": chunk_index,
        "result": result
    }

    with CHECKPOINT_PATH.open("a", encoding="utf-8") as file:
        file.write(
            json.dumps(record, ensure_ascii=False) + "\n"
        )
        file.flush()


def save_error(chunk_index, error):
    """Enregistre l'erreur sans marquer le chunk comme terminé."""

    record = {
        "chunk_index": chunk_index,
        "error": str(error)
    }

    with ERROR_PATH.open("a", encoding="utf-8") as file:
        file.write(
            json.dumps(record, ensure_ascii=False) + "\n"
        )
        file.flush()


# ============================================================
# 4. CONSTRUCTION DU RAPPORT GLOBAL
# ============================================================

def build_global_report(processed, total_chunks):

    concepts_by_key = {}
    facts_by_key = {}

    concept_conflicts = []
    all_concept_warnings = []

    rejected_facts = []
    documentary_context = []
    structured_items = []
    other_statements = []
    unresolved_statements = []
    failed_statements = []

    chunk_reports = []

    for chunk_index in sorted(processed):

        result = processed[chunk_index]

        chunk_reports.append({
            "chunk_index": chunk_index,
            **result
        })

        metadata = {
            "chunk_index": chunk_index,
            "source": result.get("source"),
            "page": result.get("page"),
            "language": result.get("language")
        }

        # ----------------------------------------------------
        # Concepts
        # ----------------------------------------------------

        for concept in result.get("concepts", []):

            name = concept.get("name", "").strip()
            concept_type = concept.get("concept_type")

            if not name:
                continue

            normalized = normalize_name(name)
            key = (normalized, concept_type)

            if key not in concepts_by_key:

                concepts_by_key[key] = {
                    **concept,
                    "provenance": []
                }

            concepts_by_key[key]["provenance"].append(metadata)

            # Même nom mais types différents : signaler, ne pas fusionner.
            for existing_key in concepts_by_key:

                if (
                    existing_key[0] == normalized
                    and existing_key[1] != concept_type
                ):
                    conflict = {
                        "name": name,
                        "types": sorted({
                            existing_key[1],
                            concept_type
                        })
                    }

                    if conflict not in concept_conflicts:
                        concept_conflicts.append(conflict)

        all_concept_warnings.extend(
            {
                **warning,
                "chunk_index": chunk_index
            }
            for warning in result.get("concept_review_warnings", [])
        )

        # ----------------------------------------------------
        # Faits acceptés : déduplication avec provenance
        # ----------------------------------------------------

        for fact in result.get("accepted_facts", []):

            key = (
                normalize_name(result.get("source") or ""),
                str(result.get("page")),
                normalize_name(fact.get("subject") or ""),
                normalize_name(fact.get("relation") or ""),
                normalize_name(fact.get("content") or ""),
                normalize_name(fact.get("evidence_quote") or "")
            )

            if key not in facts_by_key:

                facts_by_key[key] = {
                    **fact,
                    "source": result.get("source"),
                    "source_page": result.get("page"),
                    "language": result.get("language"),
                    "chunk_indices": []
                }

            if chunk_index not in facts_by_key[key]["chunk_indices"]:
                facts_by_key[key]["chunk_indices"].append(chunk_index)

        # ----------------------------------------------------
        # Autres éléments à conserver pour la revue
        # ----------------------------------------------------

        rejected_facts.extend(
            {**item, **metadata}
            for item in result.get("rejected_facts", [])
        )

        documentary_context.extend(
            {**item, **metadata}
            for item in result.get("documentary_context", [])
        )

        structured_items.extend(
            {**item, **metadata}
            for item in result.get("structured_items", [])
        )

        other_statements.extend(
            {**item, **metadata}
            for item in result.get("other_statements", [])
        )

        unresolved_statements.extend(
            {**item, **metadata}
            if isinstance(item, dict)
            else {"statement": item, **metadata}
            for item in result.get("unresolved_statements", [])
        )

        failed_statements.extend(
            {**item, **metadata}
            for item in result.get("failed_statements", [])
        )

    concepts = list(concepts_by_key.values())
    facts = list(facts_by_key.values())

    # Les chunks qui ont échoué ne figurent pas dans le checkpoint.
    failed_chunk_indices = [
        index
        for index in range(total_chunks)
        if index not in processed
    ]

    return {
        "extraction_version": "V9_BATCH",
        "total_chunks": total_chunks,
        "processed_chunks": len(processed),
        "remaining_chunks": total_chunks - len(processed),

        "concepts": concepts,
        "accepted_facts": facts,
        "rejected_facts": rejected_facts,

        "concept_type_conflicts": concept_conflicts,
        "concept_review_warnings": all_concept_warnings,

        "documentary_context": documentary_context,
        "structured_items": structured_items,
        "other_statements": other_statements,
        "unresolved_statements": unresolved_statements,
        "failed_statements": failed_statements,

        "chunks_not_in_checkpoint": failed_chunk_indices,
        "chunk_reports": chunk_reports,

        # Toujours faux : une validation humaine reste obligatoire.
        "ready_for_sql": False,

        "sql_insertion_warning": (
            "Aucune insertion SQL automatique. "
            "Une revue humaine des connaissances est obligatoire."
        )
    }


# ============================================================
# 5. EXECUTION PRINCIPALE
# ============================================================

def main():

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    print("\n========== NEUROMIND AI ==========")
    print("Extraction progressive des connaissances")

    # Charger tous les chunks.
    chunks = load_chunks()
    total_chunks = len(chunks)

    print(f"\nChunks disponibles : {total_chunks}")

    # Reprendre les résultats déjà enregistrés.
    processed = load_checkpoint()

    print(f"Chunks déjà traités : {len(processed)}")

    remaining_indices = [
        index
        for index in range(total_chunks)
        if index not in processed
    ]

    if not remaining_indices:
        print("\nTous les chunks sont déjà traités.")
    else:

        if MAX_CHUNKS_PER_RUN is None:
            batch_indices = remaining_indices
        else:
            batch_indices = remaining_indices[:MAX_CHUNKS_PER_RUN]

        print(f"Chunks à traiter maintenant : {len(batch_indices)}")

        for position, index in enumerate(batch_indices, start=1):

            chunk = chunks[index]
            metadata = chunk.get("metadata", {})

            print("\n" + "=" * 60)
            print(f"CHUNK {index + 1}/{total_chunks}")
            print(f"Lot : {position}/{len(batch_indices)}")
            print("Source :", metadata.get("source"))
            print("Page :", metadata.get("page"))
            print("Langue :", metadata.get("language"))
            print("=" * 60)

            try:

                result = extract_knowledge(
                    chunk,
                    all_chunks=chunks,
                    current_index=index
                )

                # Ajouter l'index pour la traçabilité.
                result["chunk_index"] = index

                # Sauvegarder immédiatement.
                save_checkpoint(index, result)

                processed[index] = result

                print(f"\n[SAUVEGARDE OK] Chunk {index}")

            except Exception as error:

                print(f"\n[ERREUR] Chunk {index} : {error}")

                save_error(index, error)

                print(
                    "[INFO] Ce chunk pourra être retenté "
                    "lors de la prochaine exécution."
                )

    # Construire le rapport à partir de tous les checkpoints.
    report = build_global_report(processed, total_chunks)

    REPORT_PATH.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )

    print("\n========== BILAN DU TRAITEMENT ==========")
    print("Total des chunks :", total_chunks)
    print("Chunks traités :", report["processed_chunks"])
    print("Chunks restants :", report["remaining_chunks"])
    print("Concepts extraits :", len(report["concepts"]))
    print("Faits acceptés :", len(report["accepted_facts"]))
    print("Faits rejetés :", len(report["rejected_facts"]))
    print("Éléments structurés :", len(report["structured_items"]))
    print("Fragments non résolus :", len(report["unresolved_statements"]))
    print("Conflits de types :", len(report["concept_type_conflicts"]))

    print("\nRapport enregistré :")
    print(REPORT_PATH)

    print("\nInsertion SQL automatique : NON")
    print("Revue humaine obligatoire : OUI")


if __name__ == "__main__":
    main()
