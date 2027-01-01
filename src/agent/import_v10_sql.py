"""Import sécurisé des faits V10 dans neuromind.db.

À placer dans src/agent/ puis lancer depuis la racine :
    python src/agent/import_v10_sql.py

Le script affiche d'abord un résumé. Aucune écriture n'a lieu sans saisir
exactement IMPORTER. Une sauvegarde SQLite est créée avant la transaction.
"""
from __future__ import annotations

import json
import re
import sqlite3
import unicodedata
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
REPORT_PATH = PROJECT_ROOT / "data" / "processed" / "knowledge_extraction_V10_test_review.json"
DB_PATH = PROJECT_ROOT / "data" / "sql" / "neuromind.db"


def norm(value: Any) -> str:
    value = unicodedata.normalize("NFKC", str(value or "")).casefold()
    return re.sub(r"\s+", " ", value).strip()


def load_report() -> dict:
    if not REPORT_PATH.is_file():
        raise FileNotFoundError(f"Rapport introuvable : {REPORT_PATH}")
    with REPORT_PATH.open("r", encoding="utf-8") as f:
        return json.load(f)


def columns(conn: sqlite3.Connection, table: str) -> set[str]:
    return {row[1] for row in conn.execute(f"PRAGMA table_info({table})")}


def main() -> None:
    print("=" * 72)
    print("IMPORT SQL V10 — TRANSACTION SÉCURISÉE")
    print("=" * 72)
    report = load_report()
    if not DB_PATH.is_file():
        raise FileNotFoundError(f"Base SQLite introuvable : {DB_PATH}")

    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        required = {"documents", "medical_concepts", "knowledge_facts"}
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if not required.issubset(tables):
            raise RuntimeError(f"Tables manquantes : {sorted(required - tables)}")

        doc_cols = columns(conn, "documents")
        concept_cols = columns(conn, "medical_concepts")
        fact_cols = columns(conn, "knowledge_facts")
        if not {"id", "filename"}.issubset(doc_cols):
            raise RuntimeError("Schéma documents incompatible.")
        if not {"id", "name", "concept_type", "description", "language"}.issubset(concept_cols):
            raise RuntimeError("Schéma medical_concepts incompatible.")
        expected_fact_cols = {
            "id", "subject_concept_id", "related_concept_id", "relation", "category",
            "content", "document_id", "source_page", "evidence_type", "evidence_quote",
        }
        if not expected_fact_cols.issubset(fact_cols):
            raise RuntimeError("Schéma knowledge_facts incompatible.")

        documents = {
            norm(r["filename"]): r["id"]
            for r in conn.execute("SELECT id, filename FROM documents")
        }
        existing_concepts: dict[tuple[str, str, str], int] = {}
        for r in conn.execute("SELECT id, name, concept_type, language FROM medical_concepts"):
            existing_concepts[(norm(r["name"]), norm(r["concept_type"]), norm(r["language"]))] = r["id"]

        # Types de concepts présents dans le chunk d'origine.
        local_types: dict[tuple[int, str], set[str]] = defaultdict(set)
        for chunk in report.get("chunk_reports", []):
            idx = chunk.get("chunk_index")
            if idx is None:
                continue
            for concept in chunk.get("concepts", []):
                name = norm(concept.get("name"))
                ctype = str(concept.get("concept_type") or "other").strip()
                if name:
                    local_types[(int(idx), name)].add(ctype)

        # Concepts candidats issus des provenances, séparés par langue et type.
        candidates: dict[tuple[str, str, str], dict] = {}
        candidates_by_name_lang: dict[tuple[str, str], set[str]] = defaultdict(set)
        for concept in report.get("concepts", []):
            name = str(concept.get("name") or "").strip()
            ctype = str(concept.get("concept_type") or "other").strip()
            if not name:
                continue
            for prov in concept.get("provenance", []) or []:
                language = str(prov.get("language") or "").strip()
                if not language:
                    continue
                key = (norm(name), norm(ctype), norm(language))
                candidates.setdefault(key, {"name": name, "concept_type": ctype, "language": language})
                candidates_by_name_lang[(norm(name), norm(language))].add(norm(ctype))

        existing_types_by_name_lang: dict[tuple[str, str], set[str]] = defaultdict(set)
        for name_key, type_key, lang_key in existing_concepts:
            existing_types_by_name_lang[(name_key, lang_key)].add(type_key)

        def resolve_concept(name: str | None, language: str, chunk_indices: list[int]):
            if not name:
                return None
            name_key, lang_key = norm(name), norm(language)
            observed: set[str] = set()
            for idx in chunk_indices:
                observed.update(norm(t) for t in local_types.get((int(idx), name_key), set()))
            if len(observed) == 1:
                type_key = next(iter(observed))
                key = (name_key, type_key, lang_key)
                if key in candidates or key in existing_concepts:
                    return key
                return None
            if len(observed) > 1:
                return None
            all_types = candidates_by_name_lang.get((name_key, lang_key), set()) | existing_types_by_name_lang.get((name_key, lang_key), set())
            if len(all_types) != 1:
                return None
            return (name_key, next(iter(all_types)), lang_key)

        # Clé logique des faits pour éviter toute réinsertion.
        existing_fact_keys = set()
        query = """SELECT s.name subject_name, s.language subject_language,
                          r.name related_name, f.relation, f.category, f.content,
                          d.filename source, f.source_page, f.evidence_type, f.evidence_quote
                   FROM knowledge_facts f
                   JOIN medical_concepts s ON s.id=f.subject_concept_id
                   LEFT JOIN medical_concepts r ON r.id=f.related_concept_id
                   JOIN documents d ON d.id=f.document_id"""
        for r in conn.execute(query):
            existing_fact_keys.add((
                norm(r["subject_name"]), norm(r["subject_language"]), norm(r["related_name"]),
                norm(r["relation"]), norm(r["category"]), norm(r["content"]),
                norm(r["source"]), r["source_page"], norm(r["evidence_type"]), norm(r["evidence_quote"]),
            ))

        planned_facts = []
        used_concept_keys = set()
        skipped_missing_doc = skipped_missing_concept = skipped_ambiguous = duplicate_report = 0
        seen_fact_keys = set()
        for fact in report.get("accepted_facts", []):
            source = str(fact.get("source") or "").strip()
            language = str(fact.get("language") or "").strip()
            page = fact.get("source_page")
            chunks = [int(x) for x in (fact.get("chunk_indices") or [])]
            doc_id = documents.get(norm(source))
            if doc_id is None:
                skipped_missing_doc += 1
                continue
            subject_key = resolve_concept(fact.get("subject"), language, chunks)
            related_name = str(fact.get("related_concept") or "").strip() or None
            related_key = resolve_concept(related_name, language, chunks) if related_name else None
            if subject_key is None or (related_name and related_key is None):
                names = [fact.get("subject")] + ([related_name] if related_name else [])
                unresolved = False
                ambiguous = False
                for n in names:
                    nk, lk = norm(n), norm(language)
                    types = candidates_by_name_lang.get((nk, lk), set()) | existing_types_by_name_lang.get((nk, lk), set())
                    if not types:
                        unresolved = True
                    else:
                        ambiguous = True
                if unresolved:
                    skipped_missing_concept += 1
                elif ambiguous:
                    skipped_ambiguous += 1
                continue

            key = (
                subject_key[0], lang_key if (lang_key := norm(language)) else "", norm(related_name),
                norm(fact.get("relation")), norm(fact.get("category")), norm(fact.get("content")),
                norm(source), page, norm(fact.get("evidence_type")), norm(fact.get("evidence_quote")),
            )
            if key in seen_fact_keys:
                duplicate_report += 1
                continue
            seen_fact_keys.add(key)
            if key in existing_fact_keys:
                continue
            planned_facts.append((fact, doc_id, subject_key, related_key))
            used_concept_keys.add(subject_key)
            if related_key:
                used_concept_keys.add(related_key)

        # Ne créer que les concepts effectivement nécessaires aux faits retenus.
        concepts_to_insert = [candidates[k] for k in sorted(used_concept_keys) if k not in existing_concepts]
        print(f"Rapport : {REPORT_PATH}")
        print(f"Base    : {DB_PATH}")
        print("\n--- PLAN D'IMPORTATION ---")
        print(f"Concepts à créer                 : {len(concepts_to_insert)}")
        print(f"Faits à insérer                  : {len(planned_facts)}")
        print(f"Faits ignorés (document absent)  : {skipped_missing_doc}")
        print(f"Faits ignorés (concept absent)   : {skipped_missing_concept}")
        print(f"Faits ignorés (type ambigu)      : {skipped_ambiguous}")
        print(f"Doublons dans le rapport         : {duplicate_report}")
        print("\nLes faits rejetés par V10 ne seront pas importés.")
        print("Les concepts non utilisés par les faits retenus ne seront pas créés.")
        print("La base sera sauvegardée avant toute modification.")
        confirmation = input("\nPour confirmer l'importation, tape exactement IMPORTER : ").strip()
        if confirmation != "IMPORTER":
            print("\nImportation annulée. Aucune modification effectuée.")
            return

        # Sauvegarde cohérente de la base avant toute écriture.
        backup_path = DB_PATH.with_name(f"{DB_PATH.stem}_backup_{datetime.now():%Y%m%d_%H%M%S}{DB_PATH.suffix}")
        backup_conn = sqlite3.connect(backup_path)
        try:
            conn.backup(backup_conn)
        finally:
            backup_conn.close()
        print(f"\nSauvegarde créée : {backup_path}")

        inserted_concepts = inserted_facts = 0
        try:
            conn.execute("BEGIN IMMEDIATE")
            # Recharger les IDs dans la transaction pour garantir les FK.
            concept_ids = dict(existing_concepts)
            for concept in concepts_to_insert:
                key = (norm(concept["name"]), norm(concept["concept_type"]), norm(concept["language"]))
                cur = conn.execute(
                    "INSERT INTO medical_concepts (name, concept_type, description, language) VALUES (?, ?, ?, ?)",
                    (concept["name"], concept["concept_type"], None, concept["language"]),
                )
                concept_ids[key] = cur.lastrowid
                inserted_concepts += 1

            for fact, doc_id, subject_key, related_key in planned_facts:
                subject_id = concept_ids.get(subject_key)
                related_id = concept_ids.get(related_key) if related_key else None
                if subject_id is None or (related_key and related_id is None):
                    raise RuntimeError(f"Concept introuvable au moment de l'insertion : {fact.get('subject')}")
                conn.execute(
                    """INSERT INTO knowledge_facts
                       (subject_concept_id, related_concept_id, relation, category, content,
                        document_id, source_page, evidence_type, evidence_quote)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (subject_id, related_id, fact.get("relation"), fact.get("category"),
                     fact.get("content"), doc_id, fact.get("source_page"),
                     fact.get("evidence_type"), fact.get("evidence_quote")),
                )
                inserted_facts += 1

            violations = conn.execute("PRAGMA foreign_key_check").fetchall()
            if violations:
                raise RuntimeError(f"Échec du contrôle des clés étrangères : {violations[:5]}")
            conn.commit()
        except Exception:
            conn.rollback()
            raise

        print("\n" + "=" * 72)
        print("IMPORTATION TERMINÉE AVEC SUCCÈS")
        print(f"Concepts insérés : {inserted_concepts}")
        print(f"Faits insérés    : {inserted_facts}")
        print("Contrôle FK      : OK")
        print(f"Sauvegarde       : {backup_path.name}")
        print("=" * 72)

    finally:
        conn.close()


if __name__ == "__main__":
    main()
