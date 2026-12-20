
"""
NeuroMind AI
Module de test : extraction et traitement des PDF médicaux.

Objectifs :
- Détecter automatiquement les PDF.
- Extraire le texte page par page.
- Vérifier la qualité de l'extraction.
- Identifier les pages sans texte.
- Détecter les lignes répétées.
- Classifier les pages : cover, content, references, mixed.
- Créer des chunks.
- Enregistrer les chunks au format JSONL.

IMPORTANT :
La classification est uniquement informative.
Aucune page n'est supprimée automatiquement.
"""

# ==================================================
# 1. IMPORTS
# ==================================================

import json
import re
import unicodedata

from pathlib import Path
from collections import defaultdict

from src.ingestion.pdf_loader import extract_pdf_info
from src.processing.preprocessing import create_document_chunks


# ==================================================
# 2. CONFIGURATION DES CHEMINS
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DOCUMENTS_FOLDER = PROJECT_ROOT / "data" / "documents"
OUTPUT_FOLDER = PROJECT_ROOT / "data" / "processed"

OUTPUT_FILE = OUTPUT_FOLDER / "chunks.jsonl"


# ==================================================
# 3. NORMALISATION DU TEXTE
# ==================================================

def normalize_text(text: str) -> str:
    """
    Normalise le texte pour faciliter la classification.
    """

    text = unicodedata.normalize("NFKC", text)
    text = text.lower()
    text = re.sub(r"\s+", " ", text)

    return text.strip()


# ==================================================
# 4. CLASSIFICATION DES PAGES
# ==================================================

def classify_page(page_data: dict) -> str:
    """
    Classe une page selon son contenu.

    Catégories :
    - cover : page de couverture probable.
    - content : contenu documentaire.
    - references : page bibliographique probable.
    - mixed : contenu et références présents ensemble.

    Cette fonction ne supprime aucune information.
    """

    text = page_data.get("content", "").strip()

    if not text:
        return "empty"

    normalized_text = normalize_text(text)

    lines = [
        line.strip()
        for line in text.splitlines()
        if line.strip()
    ]

    normalized_lines = [
        normalize_text(line)
        for line in lines
    ]

    # ----------------------------------------------
    # Détecter les titres bibliographiques.
    # ----------------------------------------------

    reference_headings = {
        "references",
        "bibliography",
        "références",
        "bibliographie",
        "références bibliographiques"
    }

    has_reference_heading = any(
        line.rstrip(":").strip() in reference_headings
        for line in normalized_lines
    )

    # Détecter des indices de références scientifiques.
    reference_patterns = [
        r"\bdoi\s*:",
        r"\bdoi\.org/",
        r"\bvol\.\s*\d+",
        r"\bpp?\.\s*\d+",
        r"\bet al\.",
        r"\baccessed\s+\w+",
        r"\bavailable at\b",
        r"\bhttps?://",
    ]

    reference_indicators = sum(
        len(re.findall(pattern, normalized_text))
        for pattern in reference_patterns
    )

    # Détecter les références numérotées.
    numbered_references = sum(
        bool(re.match(r"^\s*\d{1,3}[\.\)]\s+\S", line))
        for line in lines
    )

    # ----------------------------------------------
    # Déterminer si la page contient des références.
    # ----------------------------------------------

    has_references = (
        has_reference_heading
        or (
            reference_indicators >= 3
            and numbered_references >= 2
        )
    )

    # ----------------------------------------------
    # Détecter une couverture probable.
    # ----------------------------------------------

    cover_keywords = [
        "world alzheimer report",
        "executive summary",
        "risk reduction of cognitive",
        "guide parcours de soins",
        "global action plan"
    ]

    has_cover_keyword = any(
        keyword in normalized_text
        for keyword in cover_keywords
    )

    has_long_content = len(text) > 500

    if (
        has_cover_keyword
        and not has_references
        and not has_long_content
    ):
        return "cover"

    # ----------------------------------------------
    # Classification bibliographique.
    # ----------------------------------------------

    if has_reference_heading:

        # Le contenu situé après le titre est bibliographique.
        # S'il existe un contenu significatif avant le titre,
        # la page est classée comme mixte.

        heading_index = next(
            index
            for index, line in enumerate(normalized_lines)
            if line.rstrip(":").strip() in reference_headings
        )

        preceding_content = "\n".join(
            lines[:heading_index]
        ).strip()

        if len(preceding_content) >= 150:
            return "mixed"

        return "references"

    if has_references:
        return "mixed"

    return "content"


# ==================================================
# 5. ANALYSE DES PAGES
# ==================================================

def analyze_page_types(extracted_pages: list[dict]) -> dict:
    """
    Classe toutes les pages et affiche les statistiques.

    Aucune suppression automatique.
    """

    statistics = defaultdict(int)

    print("\n" + "=" * 70)
    print("             CLASSIFICATION DES PAGES")
    print("=" * 70)

    for page_data in extracted_pages:

        metadata = page_data.get("metadata", {})

        page_number = metadata.get("page")
        source = metadata.get("source", "unknown")

        page_type = classify_page(page_data)

        # Conserver le résultat dans les métadonnées.
        metadata["page_type"] = page_type

        statistics[page_type] += 1

        print(
            f"{source} | Page {page_number} "
            f"| Type : {page_type}"
        )

    print("\n===== STATISTIQUES =====")

    for page_type in [
        "cover",
        "content",
        "references",
        "mixed",
        "empty"
    ]:
        print(
            f"{page_type:<12} : {statistics[page_type]}"
        )

    print("\nClassification terminée.")

    return dict(statistics)


# ==================================================
# 6. SAUVEGARDE DES CHUNKS
# ==================================================

def save_chunks(chunks: list[dict]) -> None:
    """
    Enregistre les chunks dans un fichier JSONL.
    """

    OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)

    with OUTPUT_FILE.open("w", encoding="utf-8") as file:

        for chunk in chunks:

            file.write(
                json.dumps(chunk, ensure_ascii=False) + "\n"
            )

    print(f"\nFichier sauvegardé : {OUTPUT_FILE}")


# ==================================================
# 7. ANALYSE DES LIGNES RÉPÉTÉES
# ==================================================

def detect_repeated_lines(extracted_pages: list[dict]):
    """
    Détecte les lignes répétées et indique
    les pages où elles apparaissent.

    Aucune suppression automatique.
    """

    line_pages = defaultdict(set)

    for page_data in extracted_pages:

        page_number = page_data["metadata"]["page"]

        lines = page_data["content"].splitlines()

        unique_lines = set()

        for line in lines:

            line = unicodedata.normalize("NFKC", line)
            line = re.sub(r"\s+", " ", line).strip()

            normalized = line.lower()

            if len(normalized) >= 15:
                unique_lines.add(normalized)

        for line in unique_lines:
            line_pages[line].add(page_number)

    repeated_lines = [
        (line, pages)
        for line, pages in line_pages.items()
        if len(pages) >= 3
    ]

    repeated_lines.sort(
        key=lambda item: len(item[1]),
        reverse=True
    )

    print("\n" + "=" * 70)
    print("          ANALYSE DES LIGNES RÉPÉTÉES")
    print("=" * 70)

    if not repeated_lines:

        print("\nAucune ligne répétée détectée.")

    else:

        for line, pages in repeated_lines[:20]:

            print(f"\nOccurrences : {len(pages)}")
            print(f"Pages : {sorted(pages)}")
            print(f"Ligne : {line[:180]}")

    print("\nAnalyse terminée.")

    return repeated_lines


# ==================================================
# 8. TRAITEMENT DE TOUS LES PDF
# ==================================================

def process_all_pdfs():

    print("\n" + "=" * 65)
    print("          NEUROMIND AI - PDF INGESTION")
    print("=" * 65)

    # ----------------------------------------------
    # Vérifier le dossier des documents.
    # ----------------------------------------------

    if not DOCUMENTS_FOLDER.exists():

        print(
            f"\nERREUR : dossier introuvable : "
            f"{DOCUMENTS_FOLDER}"
        )

        return

    # Détecter automatiquement tous les PDF.
    pdf_files = sorted(DOCUMENTS_FOLDER.glob("*.pdf"))

    if not pdf_files:

        print("\nAucun fichier PDF trouvé.")

        return

    print(f"\nNombre de PDF détectés : {len(pdf_files)}")

    # ----------------------------------------------
    # Initialisation des compteurs.
    # ----------------------------------------------

    successful_documents = 0
    failed_documents = 0

    total_empty_pages = 0
    total_empty_after_cleaning = 0

    all_chunks = []

    # ----------------------------------------------
    # Traiter chaque document.
    # ----------------------------------------------

    for pdf_path in pdf_files:

        print("\n" + "-" * 65)
        print(f"DOCUMENT : {pdf_path.name}")
        print("-" * 65)

        result = extract_pdf_info(pdf_path)

        if result["status"] == "success":

            successful_documents += 1

            print(f"\nNombre de pages : {result['total_pages']}")

            print(
                f"Caractères extraits : "
                f"{result['total_characters']}"
            )

            print(
                f"Pages réellement vides : "
                f"{result['empty_pages']}"
            )

            print(
                f"Numéros des pages vides : "
                f"{result['empty_page_numbers']}"
            )

            print(
                f"Pages vides après nettoyage : "
                f"{result['empty_after_cleaning']}"
            )

            total_empty_pages += result["empty_pages"]

            total_empty_after_cleaning += len(
                result["empty_after_cleaning"]
            )

            # --------------------------------------
            # Aperçu du texte.
            # --------------------------------------

            first_page = (
                result["extracted_pages"][0]["content"]
                if result["extracted_pages"]
                else ""
            )

            print("\nAPERÇU DU TEXTE :")

            print(
                first_page[:500]
                if first_page
                else "Aucun texte extrait."
            )

            # --------------------------------------
            # Classification des pages.
            # --------------------------------------

            analyze_page_types(
                result["extracted_pages"]
            )

            # --------------------------------------
            # Avertissements.
            # --------------------------------------

            if result["empty_pages"] > 0:

                print("\nATTENTION : certaines pages")
                print("ne contiennent aucun texte extractible.")

                print("Un contrôle visuel et un OCR")
                print("pourraient être nécessaires.")

            if result["empty_after_cleaning"]:

                print("\nATTENTION : certaines pages")
                print("sont devenues vides après nettoyage.")

                print("Vérifier qu'aucune information utile")
                print("n'a été supprimée.")

            # --------------------------------------
            # Analyse des lignes répétées.
            # --------------------------------------

            detect_repeated_lines(
                result["extracted_pages"]
            )

            # --------------------------------------
            # Création des chunks.
            # --------------------------------------

            # IMPORTANT :
            # Toutes les pages sont conservées pour le moment.
            # La classification ne filtre aucune page.

            document_chunks = create_document_chunks(
                result["extracted_pages"]
            )

            all_chunks.extend(document_chunks)

            print(f"\nChunks créés : {len(document_chunks)}")
            print("Statut : SUCCÈS")

        else:

            failed_documents += 1

            print(f"\nERREUR : {result['error']}")

    # ==================================================
    # 9. SAUVEGARDE DES CHUNKS
    # ==================================================

    if all_chunks:

        save_chunks(all_chunks)

    else:

        print("\nAucun chunk à sauvegarder.")

    # ==================================================
    # 10. BILAN FINAL
    # ==================================================

    print("\n" + "=" * 65)
    print("                  BILAN FINAL")
    print("=" * 65)

    print(f"PDF détectés                : {len(pdf_files)}")
    print(f"PDF traités                 : {successful_documents}")
    print(f"PDF en erreur               : {failed_documents}")
    print(f"Pages réellement vides      : {total_empty_pages}")

    print(
        f"Pages vides après nettoyage : "
        f"{total_empty_after_cleaning}"
    )

    print(f"Total des chunks            : {len(all_chunks)}")

    print("\nExtraction et prétraitement terminés !")
    print("=" * 65)


# ==================================================
# 11. POINT D'ENTRÉE
# ==================================================

if __name__ == "__main__":

    process_all_pdfs()
