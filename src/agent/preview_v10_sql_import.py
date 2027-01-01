"""
Aperçu sécurisé de l'import V10 vers SQLite.
Ce script NE MODIFIE JAMAIS la base : aucune insertion, mise à jour ou suppression.
À placer dans src/agent/preview_v10_sql_import.py
Puis exécuter depuis la racine du projet :
    python src/agent/preview_v10_sql_import.py
"""

from __future__ import annotations

import json
import re
import sqlite3
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
REPORT_PATH = PROJECT_ROOT / "data" / "processed" / "knowledge_extraction_V10_test_review.json"
DB_PATH = PROJECT_ROOT / "data" / "sql" / "neuromind.db"


def norm(value: Any) -> str:
    """Normalisation stable pour comparer les noms sans tenir compte de la casse/espaces."""
    text = unicodedata.normalize("NFKC", str(value or "")).casefold()
    return re.sub(r"\s+", " ", text).strip()


def load_json(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"Rapport introuvable : {path}")
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def get_table_columns(conn: sqlite3.Connection, table: str) -> set[str]:
    return {row[1] for row in conn.execute(f"PRAGMA table_info({table})")}


def main() -> None:
    print("=" * 72)
    print("APERÇU SQL V10 — MODE LECTURE SEULE")
    print("=" * 72)

    report = load_json(REPORT_PATH)
    if not DB_PATH.exists():
        raise FileNotFoundError(f"Base SQLite introuvable : {DB_PATH}")

    print(f"Rapport : {REPORT_PATH}")
    print(f"Base    : {DB_PATH}")
    print("\nAucune modification ne sera effectuée.")

    # Ouvre explicitement la base en lecture seule.
    conn = sqlite3.connect(f"file:{DB_PATH.as_posix()}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row

    try:
        required_tables = {"documents", "medical_concepts", "knowledge_facts"}
        existing_tables = {
            row["name"]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            )
        }
        missing_tables = required_tables - existing_tables
        if missing_tables:
            raise RuntimeError(f"Tables manquantes dans la base : {sorted(missing_tables)}")

        doc_cols = get_table_columns(conn, "documents")
        concept_cols = get_table_columns(conn, "medical_concepts")
        fact_cols = get_table_columns(conn, "knowledge_facts")

        required_concept_cols = {"id", "name", "concept_type", "description", "language"}
        required_fact_cols = {
            "id", "subject_concept_id", "related_concept_id", "relation",
            "category", "content", "document_id", "source_page",
            "evidence_type", "evidence_quote",
        }
        if not required_concept_cols.issubset(concept_cols):
            raise RuntimeError(
                "Schéma medical_concepts inattendu. Colonnes trouvées : "
                + ", ".join(sorted(concept_cols))
            )
        if not required_fact_cols.issubset(fact_cols):
            raise RuntimeError(
                "Schéma knowledge_facts inattendu. Colonnes trouvées : "
                + ", ".join(sorted(fact_cols))
            )
        if not {"id", "filename"}.issubset(doc_cols):
            raise RuntimeError("Schéma documents inattendu.")

        # Documents existants, indexés par nom de fichier.
        documents = {
            norm(row["filename"]): row["id"]
            for row in conn.execute("SELECT id, filename FROM documents")
        }

        # Concepts déjà présents dans la base.
        existing_concepts = set()
        for row in conn.execute(
            "SELECT name, concept_type, language FROM medical_concepts"
        ):
            existing_concepts.add(
                (norm(row["name"]), norm(row["concept_type"]), norm(row["language"]))
            )

        # Faits déjà présents : clé de comparaison logique, sans dépendre des IDs générés.
        existing_fact_keys = set()
        existing_fact_rows = conn.execute("""
            SELECT
                s.name AS subject_name,
                s.language AS subject_language,
                r.name AS related_name,
                f.relation, f.category, f.content,
                d.filename AS source, f.source_page,
                f.evidence_type, f.evidence_quote
            FROM knowledge_facts f
            JOIN medical_concepts s ON s.id = f.subject_concept_id
            LEFT JOIN medical_concepts r ON r.id = f.related_concept_id
            JOIN documents d ON d.id = f.document_id
        """)
        for row in existing_fact_rows:
            existing_fact_keys.add((
                norm(row["subject_name"]), norm(row["subject_language"]),
                norm(row["related_name"]), norm(row["relation"]),
                norm(row["category"]), norm(row["content"]),
                norm(row["source"]), row["source_page"],
                norm(row["evidence_type"]), norm(row["evidence_quote"]),
            ))

        # Déterminer les types de concepts observés dans chaque chunk.
        local_types: dict[tuple[int, str], set[str]] = defaultdict(set)
        for chunk in report.get("chunk_reports", []):
            idx = chunk.get("chunk_index")
            for concept in chunk.get("concepts", []):
                name = norm(concept.get("name"))
                ctype = str(concept.get("concept_type") or "other").strip()
                if idx is not None and name:
                    local_types[(int(idx), name)].add(ctype)

        # Construire les concepts candidats par langue à partir des provenances.
        candidate_concepts: dict[tuple[str, str, str], dict] = {}
        aggregate_types: dict[tuple[str, str], set[str]] = defaultdict(set)
        for concept in report.get("concepts", []):
            name = str(concept.get("name") or "").strip()
            ctype = str(concept.get("concept_type") or "other").strip()
            if not name:
                continue
            for provenance in concept.get("provenance", []) or []:
                language = str(provenance.get("language") or "").strip()
                if not language:
                    continue
                key = (norm(name), norm(ctype), norm(language))
                aggregate_types[(norm(name), norm(language))].add(ctype)
                candidate_concepts.setdefault(key, {
                    "name": name,
                    "concept_type": ctype,
                    "language": language,
                })

        concept_to_add = [
            value for key, value in candidate_concepts.items()
            if key not in existing_concepts
        ]

        # Index des candidats par nom/langue pour résoudre les sujets des faits.
        candidates_by_name_language: dict[tuple[str, str], list[dict]] = defaultdict(list)
        for candidate in candidate_concepts.values():
            candidates_by_name_language[
                (norm(candidate["name"]), norm(candidate["language"]))
            ].append(candidate)

        # Préparer les faits sans écrire.
        planned_facts = []
        skipped_missing_document = []
        skipped_missing_concept = []
        skipped_ambiguous_type = []
        duplicate_facts_in_report = 0
        seen_report_fact_keys = set()

        for fact in report.get("accepted_facts", []):
            source = str(fact.get("source") or "").strip()
            language = str(fact.get("language") or "").strip()
            page = fact.get("source_page")
            subject = str(fact.get("subject") or "").strip()
            related = str(fact.get("related_concept") or "").strip() or None
            chunk_indices = fact.get("chunk_indices") or []

            document_id = documents.get(norm(source))
            if document_id is None:
                skipped_missing_document.append((source, page, subject))
                continue

            def resolve_concept(name: str | None) -> tuple[str, str] | None:
                if not name:
                    return None
                name_key = norm(name)
                # Priorité au type extrait dans le chunk qui a produit le fait.
                observed_types = set()
                for idx in chunk_indices:
                    observed_types.update(local_types.get((int(idx), name_key), set()))
                if len(observed_types) == 1:
                    selected_type = next(iter(observed_types))
                    key = (name_key, norm(selected_type), norm(language))
                    if key in candidate_concepts or key in existing_concepts:
                        return (name_key, norm(language))
                if len(observed_types) > 1:
                    return None

                options = candidates_by_name_language.get((name_key, norm(language)), [])
                existing_options = [
                    row for row in existing_concepts
                    if row[0] == name_key and row[2] == norm(language)
                ]
                all_types = {x["concept_type"] for x in options} | {
                    row[1] for row in existing_options
                }
                if len(all_types) == 1:
                    return (name_key, norm(language))
                return None

            if not resolve_concept(subject):
                # Distinguer concept absent et ambigu.
                available = candidates_by_name_language.get((norm(subject), norm(language)), [])
                if not available:
                    skipped_missing_concept.append((subject, language, source, page))
                else:
                    skipped_ambiguous_type.append((subject, language, source, page))
                continue

            if related and not resolve_concept(related):
                available = candidates_by_name_language.get((norm(related), norm(language)), [])
                if not available:
                    skipped_missing_concept.append((related, language, source, page))
                else:
                    skipped_ambiguous_type.append((related, language, source, page))
                continue

            key = (
                norm(subject), norm(language), norm(related),
                norm(fact.get("relation")), norm(fact.get("category")),
                norm(fact.get("content")), norm(source), page,
                norm(fact.get("evidence_type")), norm(fact.get("evidence_quote")),
            )
            if key in seen_report_fact_keys:
                duplicate_facts_in_report += 1
                continue
            seen_report_fact_keys.add(key)

            if key in existing_fact_keys:
                continue

            planned_facts.append(fact)

        # Statistiques de qualité du rapport.
        conflicts = report.get("concept_type_conflicts", [])
        warnings = report.get("concept_review_warnings", [])
        rejected = report.get("rejected_facts", [])

        print("\n--- RAPPORT D'EXTRACTION ---")
        print(f"Chunks traités                 : {report.get('processed_chunks_in_scope', 0)}")
        print(f"Concepts agrégés                : {len(report.get('concepts', []))}")
        print(f"Faits acceptés                  : {len(report.get('accepted_facts', []))}")
        print(f"Faits rejetés                   : {len(rejected)}")
        print(f"Conflits de types               : {len(conflicts)}")
        print(f"Avertissements de concepts     : {len(warnings)}")

        print("\n--- BASE EXISTANTE ---")
        print(f"Documents                      : {len(documents)}")
        print(f"Concepts déjà présents          : {len(existing_concepts)}")
        print(f"Faits déjà présents             : {len(existing_fact_keys)}")

        print("\n--- APERÇU DES INSERTIONS ---")
        print(f"Nouveaux concepts candidats     : {len(concept_to_add)}")
        print(f"Nouveaux faits candidats        : {len(planned_facts)}")
        print(f"Doublons détectés dans rapport  : {duplicate_facts_in_report}")
        print(f"Faits ignorés (document absent) : {len(skipped_missing_document)}")
        print(f"Références concept absentes     : {len(skipped_missing_concept)}")
        print(f"Types ambigus                   : {len(skipped_ambiguous_type)}")

        if skipped_missing_document:
            print("\nDocuments non trouvés (maximum 10) :")
            for item in skipped_missing_document[:10]:
                print(" -", item)

        if skipped_missing_concept:
            print("\nConcepts absents (maximum 20) :")
            for item in skipped_missing_concept[:20]:
                print(" -", item)

        if skipped_ambiguous_type:
            print("\nConcepts avec type ambigu (maximum 20) :")
            for item in skipped_ambiguous_type[:20]:
                print(" -", item)

        print("\n--- EXEMPLES DE FAITS QUI SERAIENT AJOUTÉS ---")
        for fact in planned_facts[:5]:
            print(
                f"- [{fact.get('language')}] {fact.get('subject')} "
                f"({fact.get('relation')}) — {fact.get('source')}, p.{fact.get('source_page')}"
            )
            print(f"  {fact.get('content', '')[:220]}")

        print("\n" + "=" * 72)
        print("APERÇU TERMINÉ : BASE NON MODIFIÉE.")
        print("Aucune commande INSERT, UPDATE ou DELETE n'a été exécutée.")
        print("=" * 72)

    finally:
        conn.close()


if __name__ == "__main__":
    main()
