import json
import re
import sqlite3
from pathlib import Path

from langchain_core.tools import tool


# ============================================================
# 1. CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DB_PATH = PROJECT_ROOT / "data" / "sql" / "neuromind.db"

MAX_ROWS = 30
QUERY_TIMEOUT_SECONDS = 10


# ============================================================
# 2. SECURITE SQLITE
# ============================================================

DENIED_ACTIONS = {
    sqlite3.SQLITE_INSERT, sqlite3.SQLITE_UPDATE, sqlite3.SQLITE_DELETE,
    sqlite3.SQLITE_CREATE_INDEX, sqlite3.SQLITE_CREATE_TABLE,
    sqlite3.SQLITE_CREATE_TEMP_INDEX, sqlite3.SQLITE_CREATE_TEMP_TABLE,
    sqlite3.SQLITE_CREATE_TEMP_TRIGGER, sqlite3.SQLITE_CREATE_TEMP_VIEW,
    sqlite3.SQLITE_CREATE_TRIGGER, sqlite3.SQLITE_CREATE_VIEW,
    sqlite3.SQLITE_DROP_INDEX, sqlite3.SQLITE_DROP_TABLE,
    sqlite3.SQLITE_DROP_TEMP_INDEX, sqlite3.SQLITE_DROP_TEMP_TABLE,
    sqlite3.SQLITE_DROP_TEMP_TRIGGER, sqlite3.SQLITE_DROP_TEMP_VIEW,
    sqlite3.SQLITE_DROP_TRIGGER, sqlite3.SQLITE_DROP_VIEW,
    sqlite3.SQLITE_ALTER_TABLE, sqlite3.SQLITE_ATTACH, sqlite3.SQLITE_DETACH,
    sqlite3.SQLITE_PRAGMA, sqlite3.SQLITE_TRANSACTION,
    sqlite3.SQLITE_SAVEPOINT, sqlite3.SQLITE_ANALYZE, sqlite3.SQLITE_REINDEX,
}


def _authorize(action, arg1, arg2, database_name, trigger_name):
    """Autorise les lectures et refuse les opérations de modification."""
    if action in DENIED_ACTIONS:
        return sqlite3.SQLITE_DENY
    return sqlite3.SQLITE_OK


def get_readonly_connection():
    """Ouvre la base existante en lecture seule."""
    if not DB_PATH.exists():
        raise FileNotFoundError(f"Base SQLite introuvable : {DB_PATH}")

    database_uri = f"{DB_PATH.as_uri()}?mode=ro"
    connection = sqlite3.connect(
        database_uri, uri=True, timeout=QUERY_TIMEOUT_SECONDS
    )
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA query_only = ON")
    connection.set_authorizer(_authorize)
    connection.set_progress_handler(lambda: 1, 1_000_000)
    return connection


# ============================================================
# 3. VALIDATION DE LA REQUETE
# ============================================================

def validate_sql_query(sql_query: str) -> str:
    """Accepte uniquement une instruction SELECT ou WITH ... SELECT."""
    if not isinstance(sql_query, str) or not sql_query.strip():
        raise ValueError("La requête SQL est vide.")

    query = sql_query.strip()
    query = re.sub(r"^```(?:sql)?\s*", "", query, flags=re.IGNORECASE)
    query = re.sub(r"\s*```$", "", query)

    if "--" in query or "/*" in query or "*/" in query:
        raise ValueError("Les commentaires SQL ne sont pas autorisés.")

    query = query.rstrip().removesuffix(";")
    if ";" in query:
        raise ValueError("Une seule instruction SQL est autorisée.")

    match = re.match(r"^\s*([A-Za-z]+)", query)
    if not match:
        raise ValueError("Impossible d'identifier la requête SQL.")

    if match.group(1).upper() not in {"SELECT", "WITH"}:
        raise ValueError(
            "Seules les requêtes SELECT (ou WITH ... SELECT) sont autorisées."
        )
    return query


# ============================================================
# 4. SQL TOOL
# ============================================================

@tool("search_medical_database")
def search_medical_database(sql_query: str) -> str:
    """
    Interroge la base médicale SQLite de NeuroMind AI en lecture seule.

    Utilise cet outil pour les questions nécessitant des filtres,
    des jointures, des comptages, des regroupements ou des statistiques.

    Schéma :
    documents(id, filename, language, publication_year, total_pages, document_type)
    medical_concepts(id, name, concept_type, description, language)
    knowledge_facts(
        id, subject_concept_id, related_concept_id, relation, category,
        content, document_id, source_page, evidence_type, evidence_quote
    )

    Relations :
    knowledge_facts.subject_concept_id -> medical_concepts.id
    knowledge_facts.related_concept_id -> medical_concepts.id
    knowledge_facts.document_id -> documents.id

    Pour conserver la provenance, joins knowledge_facts à documents.
    Pour le concept sujet, joins medical_concepts avec l'alias subject.
    Pour le concept associé, utilise un second JOIN avec l'alias related.

    Fournis uniquement une requête SQL SELECT.
    N'invente aucun nom de table ou de colonne.
    """
    connection = None
    try:
        query = validate_sql_query(sql_query)
        connection = get_readonly_connection()
        cursor = connection.execute(query)
        rows = cursor.fetchmany(MAX_ROWS + 1)

        truncated = len(rows) > MAX_ROWS
        rows = rows[:MAX_ROWS]

        result = {
            "success": True,
            "columns": [item[0] for item in (cursor.description or [])],
            "row_count": len(rows),
            "truncated": truncated,
            "results": [dict(row) for row in rows],
        }
        if truncated:
            result["message"] = (
                f"Résultats limités aux {MAX_ROWS} premières lignes."
            )
        return json.dumps(result, ensure_ascii=False, default=str)

    except (ValueError, sqlite3.Error, OSError) as error:
        return json.dumps(
            {"success": False, "error": str(error)},
            ensure_ascii=False,
        )
    finally:
        if connection is not None:
            connection.close()


# ============================================================
# 5. TEST LOCAL
# ============================================================

if __name__ == "__main__":
    print("SQL TOOL — TEST DE CONNEXION")
    try:
        connection = get_readonly_connection()
        counts = {
            table: connection.execute(
                f"SELECT COUNT(*) FROM {table}"
            ).fetchone()[0]
            for table in ("documents", "medical_concepts", "knowledge_facts")
        }
        connection.close()
        print(json.dumps(counts, indent=4, ensure_ascii=False))
        print("Connexion en lecture seule : OK")
    except Exception as error:
        print("Erreur :", error)
