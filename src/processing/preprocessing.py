
import re
import unicodedata

from langdetect import detect, LangDetectException


# ============================================================
# 1. CONFIGURATION
# ============================================================

CHUNK_SIZE = 700
CHUNK_OVERLAP = 100
MIN_CHUNK_SIZE = 100

EXCLUDED_PAGE_TYPES = {
    "cover",
    "administrative",
    "toc",
    "structural",
    "empty",
}

REFERENCE_HEADINGS = {
    "references",
    "reference",
    "bibliography",
    "bibliographies",
    "bibliographie",
    "bibliographies",
    "références",
    "référence",
    "références bibliographiques",
    "references bibliographiques",
}


# ============================================================
# 2. NETTOYAGE DU TEXTE
# ============================================================

def clean_text(text: str) -> str:
    """Nettoie le texte extrait des PDF sans supprimer son contenu."""

    if not text:
        return ""

    text = unicodedata.normalize("NFKC", text)

    # Caractères de contrôle inutiles
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", text)

    # Espaces horizontaux
    text = re.sub(r"[ \t]+", " ", text)

    # Espaces autour des retours à la ligne
    text = re.sub(r" *\n *", "\n", text)

    # Lignes vides répétées
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


# ============================================================
# 3. DÉTECTION DES TITRES DE RÉFÉRENCES
# ============================================================

def normalize_heading(line: str) -> str:
    """Normalise un titre pour faciliter sa comparaison."""

    line = line.strip().lower()
    line = re.sub(r"^[\d\s.:-]+", "", line)
    line = re.sub(r"[:\s]+$", "", line)

    return line


def split_content_and_references(text: str):
    """
    Sépare le contenu médical des références lorsqu'un
    titre bibliographique explicite est présent.

    Retourne :
        content, references
    """

    if not text:
        return "", ""

    lines = text.splitlines()

    for index, line in enumerate(lines):
        heading = normalize_heading(line)

        if heading in REFERENCE_HEADINGS:
            content = "\n".join(lines[:index]).strip()
            references = "\n".join(lines[index:]).strip()

            return content, references

    return text.strip(), ""


# ============================================================
# 4. DÉTECTION PRUDENTE DES RÉFÉRENCES BIBLIOGRAPHIQUES
# ============================================================

REFERENCE_INDICATORS = [
    r"https?://",
    r"www\.",
    r"doi\s*:",
    r"doi\.org",
    r"\bISBN\b",
    r"\bISSN\b",
    r"\baccessed\b",
    r"\bconsulté\b",
    r"\bGeneva\s*:",
    r"\bParis\s*:",
    r"\bLondon\s*:",
    r"\bWorld Health Organization\b",
    r"\bHaute Autorité de Santé\b",
    r"\bMinistry of Health\b",
]


def is_reference_entry(text: str) -> bool:
    """
    Détecte une entrée bibliographique probable.

    Une année seule ou une simple numérotation médicale
    ne suffit pas pour classer un passage comme référence.
    """

    if not text or not text.strip():
        return False

    text = text.strip()

    has_strong_indicator = any(
        re.search(pattern, text, re.IGNORECASE)
        for pattern in REFERENCE_INDICATORS
    )

    if has_strong_indicator:
        return True

    has_year = bool(
        re.search(r"\b(?:19|20)\d{2}\b", text)
    )

    has_publication_term = bool(
        re.search(
            r"\b(journal|volume|vol\.|pages|publisher|"
            r"éditeur|edition|report|rapport|study|étude)\b",
            text,
            re.IGNORECASE,
        )
    )

    return has_year and has_publication_term


def is_numbered_reference_start(lines: list, index: int) -> bool:
    """
    Détecte le début probable d'une référence numérotée.

    Vérifie également les lignes suivantes, car une référence
    peut être répartie sur plusieurs lignes dans un PDF.
    """

    line = lines[index].strip()

    if not line:
        return False

    numbered = re.match(
        r"^(?:\[\d+\]|\d{1,3}[.)]?)\s*(.*)$",
        line,
    )

    if not numbered:
        return False

    # Une ligne composée uniquement d'un numéro peut annoncer
    # une référence dont le texte commence à la ligne suivante.
    following_text = " ".join(
        lines[index:min(index + 3, len(lines))]
    )

    return is_reference_entry(following_text)


def remove_reference_tail(text: str) -> str:
    """
    Retire uniquement un bloc bibliographique probable
    situé dans la partie finale d'une page.

    Conditions :
    - plusieurs références détectées ;
    - références regroupées dans la partie finale ;
    - présence d'indices bibliographiques forts.

    Cette fonction reste volontairement conservatrice.
    """

    if not text:
        return ""

    lines = text.splitlines()

    if len(lines) < 4:
        return text.strip()

    reference_indices = []

    for index in range(len(lines)):
        if is_numbered_reference_start(lines, index):
            reference_indices.append(index)

    # Au moins deux entrées bibliographiques
    if len(reference_indices) < 2:
        return text.strip()

    # Chercher le début du bloc final
    candidate_start = reference_indices[-2]

    # Le bloc doit être situé dans la partie finale de la page
    if candidate_start < len(lines) * 0.50:
        return text.strip()

    # Vérifier qu'il ne reste pas trop de contenu non bibliographique
    tail_lines = lines[candidate_start:]

    tail_text = "\n".join(tail_lines)

    if not is_reference_entry(tail_text):
        # Vérifier les lignes séparément si le bloc est long
        reference_lines = sum(
            1 for line in tail_lines
            if is_reference_entry(line)
        )

        if reference_lines < 2:
            return text.strip()

    # Éviter de supprimer une page presque entièrement médicale
    remaining_text = "\n".join(lines[:candidate_start]).strip()

    if len(remaining_text) < 100:
        return text.strip()

    print("Bloc bibliographique final détecté.")

    return remaining_text


# ============================================================
# 5. DÉTECTION DE LA LANGUE
# ============================================================

def detect_language(text: str) -> str:
    """Détecte le français ou l'anglais."""

    if not text or len(text.strip()) < 20:
        return "unknown"

    try:
        language = detect(text)

        if language in ("fr", "en"):
            return language

        return "unknown"

    except LangDetectException:
        return "unknown"


# ============================================================
# 6. RECHERCHE D'UNE FIN DE CHUNK
# ============================================================

def find_chunk_end(
    text: str,
    start: int,
    target_end: int,
) -> int:
    """
    Recherche une limite naturelle pour terminer un chunk.

    Priorité :
        1. Paragraphe
        2. Retour à la ligne
        3. Fin de phrase
        4. Espace
    """

    if target_end >= len(text):
        return len(text)

    search_start = start + int(
        (target_end - start) * 0.7
    )

    # Paragraphe
    position = text.rfind(
        "\n\n",
        search_start,
        target_end,
    )

    if position != -1:
        return position

    # Retour à la ligne
    position = text.rfind(
        "\n",
        search_start,
        target_end,
    )

    if position != -1:
        return position

    # Fin de phrase
    positions = [
        text.rfind(". ", search_start, target_end),
        text.rfind("? ", search_start, target_end),
        text.rfind("! ", search_start, target_end),
    ]

    best_position = max(positions)

    if best_position != -1:
        return best_position + 1

    # Espace
    position = text.rfind(
        " ",
        search_start,
        target_end,
    )

    if position != -1:
        return position

    return target_end


# ============================================================
# 7. DÉCOUPAGE EN CHUNKS
# ============================================================

def split_into_chunks(
    text: str,
    chunk_size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP,
) -> list:
    """
    Découpe un texte en chunks avec chevauchement.

    Les limites naturelles sont privilégiées afin
    de conserver le contexte des passages.
    """

    if not text:
        return []

    if chunk_size <= 0:
        raise ValueError(
            "chunk_size doit être supérieur à zéro."
        )

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError(
            "overlap doit être compris entre 0 et chunk_size."
        )

    chunks = []

    start = 0
    text_length = len(text)

    while start < text_length:

        target_end = min(
            start + chunk_size,
            text_length,
        )

        end = find_chunk_end(
            text,
            start,
            target_end,
        )

        if end <= start:
            end = target_end

        chunk = text[start:end].strip()

        if len(chunk) >= MIN_CHUNK_SIZE:
            chunks.append(chunk)

        if end >= text_length:
            break

        next_start = max(
            0,
            end - overlap,
        )

        if next_start <= start:
            next_start = end

        start = next_start

    return chunks


# ============================================================
# 8. CRÉATION DES CHUNKS AVEC MÉTADONNÉES
# ============================================================

def create_document_chunks(
    extracted_pages: list,
    chunk_size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP,
) -> list:
    """
    Transforme les pages extraites des PDF en chunks.

    Chaque chunk contient :
        - content
        - metadata

    Les métadonnées conservent :
        - source
        - page
        - chunk_index
        - language
        - page_type
    """

    all_chunks = []

    for page_data in extracted_pages:

        page_content = page_data.get(
            "content",
            "",
        )

        metadata = page_data.get(
            "metadata",
            {},
        ).copy()

        # Ignorer les pages explicitement non indexables
        if not metadata.get("include_in_index", True):
            continue

        page_type = metadata.get(
            "page_type",
            "content",
        )

        if page_type in EXCLUDED_PAGE_TYPES:
            continue

        # Nettoyage
        cleaned_text = clean_text(page_content)

        if not cleaned_text:
            continue

        # Séparation des références explicites
        medical_content, _references = (
            split_content_and_references(cleaned_text)
        )

        # Suppression prudente des références finales
        medical_content = remove_reference_tail(
            medical_content
        )

        if not medical_content:
            continue

        # Détection de langue
        language = detect_language(
            medical_content
        )

        # Découpage
        page_chunks = split_into_chunks(
            medical_content,
            chunk_size=chunk_size,
            overlap=overlap,
        )

        for chunk_index, chunk_content in enumerate(
            page_chunks,
            start=1,
        ):

            chunk_metadata = metadata.copy()

            chunk_metadata.update({
                "chunk_index": chunk_index,
                "language": language,
                "page_type": page_type,
            })

            all_chunks.append({
                "content": chunk_content,
                "metadata": chunk_metadata,
            })

    return all_chunks


# ============================================================
# 9. TEST LOCAL
# ============================================================

if __name__ == "__main__":

    print("\n===== TEST PREPROCESSING =====")

    test_text = """
    La maladie d'Alzheimer est une maladie neurodégénérative.
    Elle affecte progressivement la mémoire et les fonctions cognitives.

    References

    1. World Health Organization. Dementia report.
    Geneva: WHO; 2025. https://www.who.int/

    2. Haute Autorité de Santé.
    Diagnostic de la maladie d'Alzheimer. Paris; 2024.
    """

    cleaned = clean_text(test_text)

    content, references = split_content_and_references(
        cleaned
    )

    print("\nContenu médical :")
    print(content)

    print("\nRéférences détectées :")
    print(references)

    chunks = split_into_chunks(
        content,
        chunk_size=CHUNK_SIZE,
        overlap=CHUNK_OVERLAP,
    )

    print("\nNombre de chunks :", len(chunks))

    for index, chunk in enumerate(chunks, start=1):
        print(f"\nChunk {index}:")
        print(chunk)

    print("\n===== FIN DU TEST =====")
