
import sqlite3
from pathlib import Path


# ============================================================
# 1. CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DB_PATH = PROJECT_ROOT / "data" / "sql" / "neuromind.db"


# ============================================================
# 2. CONNEXION A LA BASE DE DONNEES
# ============================================================

def get_connection():
    """Créer une connexion SQLite."""

    DB_PATH.parent.mkdir(parents=True, exist_ok=True)

    connection = sqlite3.connect(DB_PATH)

    # Activer les clés étrangères
    connection.execute("PRAGMA foreign_keys = ON")

    return connection


# ============================================================
# 3. SUPPRESSION DES ANCIENNES TABLES
# ============================================================

def remove_old_tables():
    """
    Supprimer les anciennes tables :
    conditions, symptoms, condition_symptoms.

    Attention : cette opération supprime définitivement
    leur contenu. Nous l'utilisons ici car elles sont vides.
    """

    connection = get_connection()
    cursor = connection.cursor()

    cursor.execute("DROP TABLE IF EXISTS condition_symptoms")
    cursor.execute("DROP TABLE IF EXISTS symptoms")
    cursor.execute("DROP TABLE IF EXISTS conditions")

    connection.commit()
    connection.close()

    print("Anciennes tables supprimées avec succès.")


# ============================================================
# 4. CREATION DES NOUVELLES TABLES
# ============================================================

def create_tables():

    connection = get_connection()
    cursor = connection.cursor()

    # --------------------------------------------------------
    # TABLE 1 : DOCUMENTS
    # --------------------------------------------------------

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS documents (

            id INTEGER PRIMARY KEY AUTOINCREMENT,

            filename TEXT NOT NULL UNIQUE,

            language TEXT,

            publication_year INTEGER,

            total_pages INTEGER,

            document_type TEXT
        )
    """)

    # --------------------------------------------------------
    # TABLE 2 : MEDICAL CONCEPTS
    # --------------------------------------------------------

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS medical_concepts (

            id INTEGER PRIMARY KEY AUTOINCREMENT,

            name TEXT NOT NULL,

            concept_type TEXT NOT NULL,

            description TEXT,

            language TEXT,

            UNIQUE(name, concept_type, language)
        )
    """)

    # --------------------------------------------------------
    # TABLE 3 : KNOWLEDGE FACTS
    # --------------------------------------------------------

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS knowledge_facts (

            id INTEGER PRIMARY KEY AUTOINCREMENT,

            subject_concept_id INTEGER NOT NULL,

            related_concept_id INTEGER,

            relation TEXT NOT NULL,

            category TEXT NOT NULL,

            content TEXT NOT NULL,

            document_id INTEGER NOT NULL,

            source_page INTEGER,

            evidence_type TEXT,

            FOREIGN KEY (subject_concept_id)
                REFERENCES medical_concepts(id),

            FOREIGN KEY (related_concept_id)
                REFERENCES medical_concepts(id),

            FOREIGN KEY (document_id)
                REFERENCES documents(id)
        )
    """)

    connection.commit()
    connection.close()

    print("Les trois nouvelles tables ont été créées.")


# ============================================================
# 5. VERIFICATION DES TABLES
# ============================================================

def show_tables():

    connection = get_connection()
    cursor = connection.cursor()

    cursor.execute("""
        SELECT name
        FROM sqlite_master
        WHERE type = 'table'
        AND name NOT LIKE 'sqlite_%'
        ORDER BY name
    """)

    tables = cursor.fetchall()

    print("\n===== TABLES DISPONIBLES =====")

    for table in tables:

        table_name = table[0]

        cursor.execute(
            f"SELECT COUNT(*) FROM [{table_name}]"
        )

        count = cursor.fetchone()[0]

        print(f"{table_name} : {count} enregistrement(s)")

    connection.close()


# ============================================================
# 6. EXECUTION PRINCIPALE
# ============================================================

if __name__ == "__main__":

    # Ne pas supprimer les tables existantes !
    show_tables()