"""
Extraction progressive V10 - test isolé.
Ne modifie pas les checkpoints, erreurs ou rapports précédents.
"""

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.agent.extract_knowledge import load_chunks, extract_knowledge, normalize_name

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
CHECKPOINT_PATH = PROCESSED_DIR / "knowledge_extraction_V10_test_checkpoint.jsonl"
ERROR_PATH = PROCESSED_DIR / "knowledge_extraction_V10_test_errors.jsonl"
REPORT_PATH = PROCESSED_DIR / "knowledge_extraction_V10_test_review.json"

MAX_CHUNKS_PER_RUN = 50
TEST_FIRST_TEN_ONLY = False


def load_checkpoint():
    """Charge le checkpoint V10 ; la dernière entrée d'un index prévaut."""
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
                if not isinstance(index, int) or index < 0 or not isinstance(result, dict):
                    raise ValueError("Structure de checkpoint invalide.")
                processed[index] = result
            except (json.JSONDecodeError, KeyError, TypeError, ValueError) as error:
                raise ValueError(
                    f"Checkpoint V10 invalide à la ligne {line_number}: {error}"
                ) from error
    return processed


def save_checkpoint(chunk_index, result, processed):
    """Réécrit atomiquement le checkpoint pour éviter les doublons d'index."""
    updated = dict(processed)
    updated[chunk_index] = result
    temp_path = CHECKPOINT_PATH.with_suffix(".jsonl.tmp")

    with temp_path.open("w", encoding="utf-8") as file:
        for index in sorted(updated):
            file.write(json.dumps({
                "chunk_index": index,
                "result": updated[index]
            }, ensure_ascii=False) + "\n")
        file.flush()

    temp_path.replace(CHECKPOINT_PATH)
    processed.clear()
    processed.update(updated)


def save_error(chunk_index, error):
    with ERROR_PATH.open("a", encoding="utf-8") as file:
        file.write(json.dumps({
            "chunk_index": chunk_index,
            "error": str(error)
        }, ensure_ascii=False) + "\n")
        file.flush()


def build_global_report(processed, total_chunks):
    concepts_by_key = {}
    facts_by_key = {}
    conflicts_by_name = {}
    warnings = []
    rejected_facts = []
    documentary_context = []
    structured_items = []
    other_statements = []
    unresolved_statements = []
    failed_statements = []
    chunk_reports = []

    for chunk_index in sorted(processed):
        result = processed[chunk_index]
        chunk_reports.append({"chunk_index": chunk_index, **result})
        metadata = {
            "chunk_index": chunk_index,
            "source": result.get("source"),
            "page": result.get("page"),
            "language": result.get("language")
        }

        for concept in result.get("concepts", []):
            if not isinstance(concept, dict):
                continue
            name = str(concept.get("name") or "").strip()
            kind = concept.get("concept_type")
            if not name or not kind:
                continue

            normalized = normalize_name(name)
            key = (normalized, kind)
            if key not in concepts_by_key:
                concepts_by_key[key] = {**concept, "provenance": []}
            if metadata not in concepts_by_key[key]["provenance"]:
                concepts_by_key[key]["provenance"].append(metadata)

            entry = conflicts_by_name.setdefault(normalized, {
                "name": name, "types": set(), "occurrences": []
            })
            entry["types"].add(kind)
            entry["occurrences"].append({**metadata, "proposed_type": kind})

        for item in result.get("concept_type_conflicts", []):
            if not isinstance(item, dict):
                continue
            name = str(item.get("concept") or item.get("name") or "").strip()
            if not name:
                continue
            normalized = normalize_name(name)
            entry = conflicts_by_name.setdefault(normalized, {
                "name": name, "types": set(), "occurrences": []
            })
            entry["types"].update(item.get("proposed_types", []))
            if item.get("concept_type"):
                entry["types"].add(item["concept_type"])
            entry["occurrences"].append({
                **metadata,
                "scope": item.get("scope"),
                "statement": item.get("statement")
            })

        warnings.extend(
            {**item, "chunk_index": chunk_index}
            for item in result.get("concept_review_warnings", [])
            if isinstance(item, dict)
        )

        for fact in result.get("accepted_facts", []):
            if not isinstance(fact, dict):
                continue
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

        for field, destination in (
            ("rejected_facts", rejected_facts),
            ("documentary_context", documentary_context),
            ("structured_items", structured_items),
            ("other_statements", other_statements),
            ("failed_statements", failed_statements)
        ):
            destination.extend(
                {**item, **metadata}
                for item in result.get(field, [])
                if isinstance(item, dict)
            )

        unresolved_statements.extend(
            ({**item, **metadata} if isinstance(item, dict)
             else {"statement": item, **metadata})
            for item in result.get("unresolved_statements", [])
        )

    if TEST_FIRST_TEN_ONLY:
        scope = set(range(min(10, total_chunks)))
    else:
        scope = set(range(total_chunks))

    conflicts = [
        {
            "name": entry["name"],
            "types": sorted(entry["types"]),
            "occurrences": entry["occurrences"]
        }
        for entry in conflicts_by_name.values()
        if len(entry["types"]) > 1
    ]

    return {
        "extraction_version": "V10_BATCH_TEST",
        "test_first_ten_only": TEST_FIRST_TEN_ONLY,
        "total_chunks_in_corpus": total_chunks,
        "chunks_in_test_scope": len(scope),
        "processed_chunks_in_scope": len(scope.intersection(processed)),
        "remaining_chunks_in_scope": len(scope - set(processed)),
        "processed_chunk_indices": sorted(scope.intersection(processed)),
        "chunks_not_in_checkpoint": sorted(scope - set(processed)),
        "concepts": list(concepts_by_key.values()),
        "accepted_facts": list(facts_by_key.values()),
        "rejected_facts": rejected_facts,
        "concept_type_conflicts": conflicts,
        "concept_review_warnings": warnings,
        "documentary_context": documentary_context,
        "structured_items": structured_items,
        "other_statements": other_statements,
        "unresolved_statements": unresolved_statements,
        "failed_statements": failed_statements,
        "chunk_reports": chunk_reports,
        "ready_for_sql": False,
        "sql_insertion_warning": (
            "Aucune insertion SQL automatique. Revue humaine obligatoire."
        )
    }


def main():
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    print("\n========== NEUROMIND AI - TEST V10 ==========")
    print("Checkpoint isolé :", CHECKPOINT_PATH.name)
    print("Rapport isolé :", REPORT_PATH.name)

    chunks = load_chunks()
    total_chunks = len(chunks)
    processed = load_checkpoint()

    print("Chunks disponibles :", total_chunks)
    print("Chunks déjà traités dans le checkpoint V10 :", len(processed))

    scope = list(range(min(10, total_chunks))) if TEST_FIRST_TEN_ONLY else list(range(total_chunks))
    remaining = [i for i in scope if i not in processed]
    batch = remaining if MAX_CHUNKS_PER_RUN is None else remaining[:MAX_CHUNKS_PER_RUN]

    print("Périmètre :", "10 premiers chunks" if TEST_FIRST_TEN_ONLY else "corpus complet")
    print("Chunks déjà traités dans ce périmètre :", len(scope) - len(remaining))
    print("Chunks à traiter maintenant :", len(batch))

    for position, index in enumerate(batch, start=1):
        chunk = chunks[index]
        metadata = chunk.get("metadata", {})
        print("\n" + "=" * 60)
        print(f"CHUNK {index + 1}/{total_chunks} | Lot {position}/{len(batch)}")
        print("Source :", metadata.get("source"))
        print("Page :", metadata.get("page"))
        print("Langue :", metadata.get("language"))
        print("=" * 60)

        try:
            result = extract_knowledge(
                chunk, all_chunks=chunks, current_index=index
            )
            if not isinstance(result, dict):
                raise ValueError("extract_knowledge n'a pas retourné un dictionnaire.")
            result["chunk_index"] = index
            save_checkpoint(index, result, processed)
            print(f"[SAUVEGARDE V10 OK] Chunk {index}")
        except Exception as error:
            print(f"[ERREUR] Chunk {index} : {error}")
            save_error(index, error)
            print("[INFO] Le chunk sera retenté à la prochaine exécution.")

    report = build_global_report(processed, total_chunks)
    REPORT_PATH.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )

    print("\n========== BILAN TEST V10 ==========")
    print("Chunks dans le périmètre :", report["chunks_in_test_scope"])
    print("Chunks traités :", report["processed_chunks_in_scope"])
    print("Chunks restants :", report["remaining_chunks_in_scope"])
    print("Concepts extraits :", len(report["concepts"]))
    print("Faits acceptés :", len(report["accepted_facts"]))
    print("Faits rejetés :", len(report["rejected_facts"]))
    print("Éléments structurés :", len(report["structured_items"]))
    print("Fragments non résolus :", len(report["unresolved_statements"]))
    print("Conflits de types :", len(report["concept_type_conflicts"]))
    print("Rapport :", REPORT_PATH)
    print("Insertion SQL automatique : NON")


if __name__ == "__main__":
    main()
