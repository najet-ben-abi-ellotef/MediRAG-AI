
import sqlite3
from pathlib import Path


# Chemin de la base SQLite
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DB_PATH = PROJECT_ROOT / "data" / "sql" / "neuromind.db"


# ============================================================
# DOCUMENTS DU CORPUS NEUROMIND AI
# ============================================================

DOCUMENTS = [
    {
        "filename": "World-Alzheimer-Report-2025.pdf",
        "language": "en",
        "publication_year": 2025,
        "total_pages": 144,
        "document_type": "International report"
    },
    {
        "filename": "reco2clics_maladie_d_alzheimer_et_maladies_apparentees_diagnostic_et_prise_en_charge_2012-01-16_14-17-37_906.pdf",
        "language": "fr",
        "publication_year": 2012,
        "total_pages": 29,
        "document_type": "HAS recommendations"
    },
    {
        "filename": "parcours_de_soins_alzheimer.pdf",
        "language": "fr",
        "publication_year": None,
        "total_pages": 35,
        "document_type": "Care pathway"
    },
    {
        "filename": "WHO_Guidelines_Risk_Reduction_Cognitive_Decline_Dementia_2026.pdf",
        "language": "en",
        "publication_year": 2026,
        "total_pages": 18,
        "document_type": "WHO guidelines"
    },
    {
        "filename": "WHO_Global_Action_Plan_Public_Health_Response_to_Dementia_2017-2025.pdf",
        "language": "en",
        "publication_year": 2017,
        "total_pages": 27,
        "document_type": "WHO action plan"
    }
]


# ============================================================
# INSERTION DES DOCUMENTS
# ============================================================

def insert_documents():

    connection = sqlite3.connect(DB_PATH)
    cursor = connection.cursor()

    for document in DOCUMENTS:

        cursor.execute("""
            INSERT OR IGNORE INTO documents (
                filename,
                language,
                publication_year,
                total_pages,
                document_type
            )
            VALUES (?, ?, ?, ?, ?)
        """, (
            document["filename"],
            document["language"],
            document["publication_year"],
            document["total_pages"],
            document["document_type"]
        ))

    connection.commit()

    print("\n===== DOCUMENTS ENREGISTRES =====")

    cursor.execute("""
        SELECT id, filename, language, publication_year, total_pages
        FROM documents
        ORDER BY id
    """)

    for row in cursor.fetchall():
        print(row)

    cursor.execute("SELECT COUNT(*) FROM documents")
    total = cursor.fetchone()[0]

    print(f"\nNombre total de documents : {total}")

    connection.close()


if __name__ == "__main__":
    insert_documents()
