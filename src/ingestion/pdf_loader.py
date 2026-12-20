
"""
NeuroMind AI
Module de chargement et d'extraction des PDF médicaux.

Responsabilités :
- Ouvrir les documents PDF.
- Extraire le texte page par page.
- Conserver les métadonnées.
- Supprimer les en-têtes et pieds de page connus.
- Supprimer les numéros de page isolés.
- Détecter les pages sans texte.
- Classifier les pages structurelles.
- Indiquer les pages à indexer dans le RAG.
"""

from pathlib import Path
import re
import unicodedata

import pymupdf


# ==================================================
# 1. CONFIGURATION DES DOCUMENTS
# ==================================================

DOCUMENT_PATTERNS = {
    "has_parcours": [
        "guide du parcours de soins des patients",
        "d'alzheimer ou à une maladie apparentée",
        "has les parcours de soins / mai 2018"
    ],

    "world_alzheimer_report": [
        "alzheimer's disease international | world alzheimer report 2025"
    ]
}


# ==================================================
# 2. NORMALISATION DES LIGNES
# ==================================================

def normalize_line(text: str) -> str:
    """Normalise une ligne pour faciliter sa comparaison."""

    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\u2019", "'")
    text = re.sub(r"\s+", " ", text)

    return text.strip().lower()


# ==================================================
# 3. IDENTIFICATION DU DOCUMENT
# ==================================================

def get_document_type(filename: str) -> str:
    """
    Identifie le document à partir de son nom.

    Les suffixes comme (2), (3) sont ignorés.
    """

    name = normalize_line(Path(filename).stem)

    name = re.sub(r"\s*\(\d+\)$", "", name)

    if "world-alzheimer-report-2025" in name:
        return "world_alzheimer_report"

    if "reco2clics" in name:
        return "has_diagnostic"

    if "parcours_de_soins_alzheimer" in name:
        return "has_parcours"

    if "who_guidelines_risk_reduction" in name:
        return "who_guidelines"

    if "who_global_action_plan" in name:
        return "who_action_plan"

    return "unknown"


# ==================================================
# 4. CLASSIFICATION DES PAGES
# ==================================================

def classify_page(filename: str, page_number: int) -> str:
    """
    Classe les pages structurelles connues.

    page_number commence à 1.
    Les pages non spécifiées sont considérées comme du contenu.
    """

    document_type = get_document_type(filename)

    excluded_pages = {

        "world_alzheimer_report": {
            1: "cover",
            3: "cover",
            4: "administrative",
            5: "toc",
            6: "toc",
            29: "structural",
            56: "structural",
            143: "structural"
        },

        "has_diagnostic": {
            1: "cover"
        },

        "has_parcours": {
            1: "cover",
            2: "administrative",
            3: "toc",
            4: "administrative"
        },

        "who_guidelines": {
            1: "cover",
            2: "administrative"
        },

        "who_action_plan": {
            1: "cover",
            2: "cover",
            4: "toc"
        }
    }

    return excluded_pages.get(
        document_type, {}
    ).get(page_number, "content")


def should_index_page(page_type: str) -> bool:
    """Détermine si une page doit être indexée dans le RAG."""

    excluded_types = {
        "cover",
        "administrative",
        "toc",
        "structural",
        "empty"
    }

    return page_type not in excluded_types


# ==================================================
# 5. IDENTIFICATION DES NUMÉROS DE PAGE
# ==================================================

def is_page_number(
    line: str,
    y_position: float,
    page_height: float
) -> bool:
    """Détecte les numéros isolés dans les marges."""

    normalized = line.strip()

    if not re.fullmatch(r"\d{1,4}", normalized):
        return False

    top_limit = page_height * 0.08
    bottom_limit = page_height * 0.92

    return (
        y_position < top_limit
        or y_position > bottom_limit
    )


# ==================================================
# 6. IDENTIFICATION DES EN-TÊTES
# ==================================================

def is_repeated_header(
    line: str,
    filename: str,
    y_position: float,
    page_height: float,
    page_number: int
) -> bool:
    """Identifie les en-têtes connus dans la zone supérieure."""

    if page_number == 1:
        return False

    document_type = get_document_type(filename)
    normalized_line = normalize_line(line)

    # Récupérer les motifs correspondant au type réel du document.
    patterns = DOCUMENT_PATTERNS.get(document_type, [])

    top_limit = page_height * 0.16

    if y_position > top_limit:
        return False

    return any(
        pattern in normalized_line
        for pattern in patterns
    )


# ==================================================
# 7. IDENTIFICATION DES PIEDS DE PAGE
# ==================================================

def is_repeated_footer(
    line: str,
    filename: str,
    y_position: float,
    page_height: float
) -> bool:
    """Identifie les pieds de page connus."""

    document_type = get_document_type(filename)
    normalized_line = normalize_line(line)

    bottom_limit = page_height * 0.88

    if y_position < bottom_limit:
        return False

    if document_type == "has_parcours":

        return (
            "has" in normalized_line
            and "parcours de soins" in normalized_line
            and "mai 2018" in normalized_line
        )

    return False


# ==================================================
# 8. EXTRACTION DU TEXTE D'UNE PAGE
# ==================================================

def extract_page_text(
    page,
    filename: str,
    page_number: int,
    remove_headers: bool = True
) -> str:
    """
    Extrait le texte d'une page.

    Supprime :
    - Les en-têtes connus.
    - Les pieds de page connus.
    - Les numéros de page isolés dans les marges.
    """

    page_height = page.rect.height
    page_data = page.get_text("dict")

    extracted_lines = []

    for block in page_data["blocks"]:

        if "lines" not in block:
            continue

        for line_data in block["lines"]:

            line_text = "".join(
                span["text"]
                for span in line_data["spans"]
            ).strip()

            if not line_text:
                continue

            y_top = line_data["bbox"][1]
            y_bottom = line_data["bbox"][3]

            if remove_headers:

                if is_page_number(
                    line_text,
                    y_top,
                    page_height
                ):
                    continue

                if is_repeated_header(
                    line_text,
                    filename,
                    y_top,
                    page_height,
                    page_number
                ):
                    continue

                if is_repeated_footer(
                    line_text,
                    filename,
                    y_bottom,
                    page_height
                ):
                    continue

            extracted_lines.append(line_text)

    return "\n".join(extracted_lines).strip()


# ==================================================
# 9. EXTRACTION D'UN DOCUMENT PDF
# ==================================================

def extract_pdf_info(pdf_path: Path) -> dict:
    """
    Extrait un PDF page par page.

    Retourne :
    - Le nombre total de pages.
    - Le nombre de caractères extraits.
    - Les pages réellement sans texte.
    - Les pages vides après nettoyage.
    - Les pages extraites et leurs métadonnées.
    """

    pdf_path = Path(pdf_path)

    empty_page_numbers = []
    empty_after_cleaning = []
    extracted_pages = []

    empty_pages = 0
    total_characters = 0
    total_pages = 0

    try:

        with pymupdf.open(pdf_path) as pdf:

            total_pages = len(pdf)

            for page_number, page in enumerate(pdf, start=1):

                # 1. Vérifier si la page contient du texte brut.
                raw_text = page.get_text("text").strip()

                if not raw_text:
                    empty_pages += 1
                    empty_page_numbers.append(page_number)
                    continue

                # 2. Extraire le texte avec nettoyage.
                text = extract_page_text(
                    page,
                    pdf_path.name,
                    page_number,
                    remove_headers=True
                )

                if not text:
                    empty_after_cleaning.append(page_number)
                    continue

                total_characters += len(text)

                # 3. Classifier la page.
                page_type = classify_page(
                    pdf_path.name,
                    page_number
                )

                # 4. Déterminer si elle doit être indexée.
                include_in_index = should_index_page(page_type)

                # 5. Conserver le contenu et les métadonnées.
                extracted_pages.append({

                    "content": text,

                    "metadata": {
                        "source": pdf_path.name,
                        "page": page_number,
                        "language": "unknown",
                        "page_type": page_type,
                        "include_in_index": include_in_index
                    }
                })

        return {

            "filename": pdf_path.name,
            "total_pages": total_pages,
            "total_characters": total_characters,
            "empty_pages": empty_pages,
            "empty_page_numbers": empty_page_numbers,
            "empty_after_cleaning": empty_after_cleaning,
            "extracted_pages": extracted_pages,
            "status": "success"
        }

    except Exception as error:

        return {
            "filename": pdf_path.name,
            "status": "error",
            "error": str(error)
        }


# ==================================================
# 10. DÉTECTION DES IMAGES
# ==================================================

def detect_page_images(page) -> list[dict]:
    """
    Détecte les images présentes dans une page PDF.

    Retourne leurs dimensions, leur position et leur surface.
    """

    images = page.get_image_info(xrefs=True)

    detected_images = []

    for image in images:

        bbox = image.get("bbox")

        if not bbox:
            continue

        width = image.get("width", 0)
        height = image.get("height", 0)

        detected_images.append({

            "width": width,
            "height": height,

            "bbox": tuple(bbox),

            "area": round(
                (bbox[2] - bbox[0]) * (bbox[3] - bbox[1]),
                2
            )
        })

    return detected_images
