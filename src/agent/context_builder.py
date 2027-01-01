import json
import re


# ============================================================
# 1. CONSTRUCTION DU CONTEXTE DOCUMENTAIRE
# ============================================================

def build_context(tool_result: str):
    """Transforme les résultats du Document Tool en passages D1, D2..."""
    try:
        data = tool_result if isinstance(tool_result, dict) else json.loads(tool_result)
    except (TypeError, json.JSONDecodeError):
        return {"context": "Résultat documentaire illisible.", "sources": {}}

    if not data.get("success"):
        return {
            "context": "Aucun résultat documentaire disponible.",
            "sources": {},
        }

    context_parts = []
    sources = {}

    for index, result in enumerate(data.get("results", []), start=1):
        citation_id = f"D{index}"
        content = result.get("content", "")
        source = result.get("source", "Inconnue")
        page = result.get("page", "Inconnue")
        language = result.get("language", "Inconnue")

        sources[citation_id] = {
            "source": source,
            "page": page,
            "language": language,
            "kind": "document",
        }

        context_parts.append(f"[{citation_id}]\nContenu : {content}")

    return {
        "context": "\n\n".join(context_parts),
        "sources": sources,
    }


# ============================================================
# 2. CONSTRUCTION DU CONTEXTE SQL
# ============================================================

def build_sql_context(tool_result: str):
    """Transforme les résultats JSON du SQL Tool en lignes SQL1, SQL2..."""

    try:
        data = tool_result if isinstance(tool_result, dict) else json.loads(tool_result)
    except (TypeError, json.JSONDecodeError):
        return {
            "context": "Résultat SQL illisible.",
            "sources": {},
            "success": False,
            "row_count": 0,
        }

    if not data.get("success"):
        error = data.get("error", "Erreur SQL inconnue.")
        return {
            "context": f"La recherche SQL a échoué : {error}",
            "sources": {},
            "success": False,
            "row_count": 0,
        }

    rows = data.get("results", [])
    context_parts = []
    sources = {}

    for index, row in enumerate(rows, start=1):
        citation_id = f"SQL{index}"

        row_lines = [
            f"{key}: {value}" for key, value in row.items()
        ]

        context_parts.append(
            f"[{citation_id}]\n" + "\n".join(row_lines)
        )

        filename = (
            row.get("filename")
            or row.get("source")
            or row.get("document")
        )

        page = row.get("source_page") or row.get("page")
        language = row.get("language", "Inconnue")

        # Une source SQL est créée même pour COUNT(*)
        # ou les résultats sans nom de document.
        sources[citation_id] = {
            "source": filename or "Base de données médicale NeuroMind AI",
            "page": page if page is not None else None,
            "language": language,
            "kind": "sql",
        }

    if not rows:
        context = "La requête SQL n'a retourné aucun résultat."
    else:
        context = "\n\n".join(context_parts)

    if data.get("truncated"):
        context += "\n\nAttention : résultats limités par le SQL Tool."

    return {
        "context": context,
        "sources": sources,
        "success": True,
        "row_count": data.get("row_count", len(rows)),
    }


# ============================================================
# 3. CONSTRUCTION DU CONTEXTE WEB
# ============================================================

def build_web_context(tool_result: str):
    """Transforme les résultats Web en sources W1, W2... avec URL traçable."""

    try:
        data = tool_result if isinstance(tool_result, dict) else json.loads(tool_result)
    except (TypeError, json.JSONDecodeError):
        return {
            "context": "Résultat Web illisible.",
            "sources": {},
            "success": False,
        }

    if not data.get("success"):
        return {
            "context": "La recherche Web n'a pas abouti : "
                       + str(data.get("error", "erreur inconnue")),
            "sources": {},
            "success": False,
        }

    parts = []
    sources = {}

    for index, item in enumerate(data.get("results", []), start=1):
        citation_id = f"W{index}"

        title = item.get("title", "Résultat Web")
        url = item.get("url", "")
        snippet = item.get("snippet", "")

        parts.append(
            f"[{citation_id}] Titre : {title}\n"
            f"Domaine : {item.get('source', '')}\n"
            f"URL : {url}\n"
            f"Extrait : {snippet}"
        )

        sources[citation_id] = {
            "source": title,
            "url": url,
            "page": None,
            "kind": "web",
        }

    return {
        "context": "\n\n".join(parts) if parts else "Aucun résultat Web pertinent.",
        "sources": sources,
        "success": True,
        "row_count": len(parts),
    }


# ============================================================
# 4. VALIDATION DES CITATIONS
# ============================================================

_CITATION_RE = re.compile(
    r"\[(D\d+|SQL\d+|W\d+)\]"
    r"|\((D\d+|SQL\d+|W\d+)(?:\s*,\s*page\s*\d+)?\)",
    re.IGNORECASE,
)


def _extract_citations(text: str):
    return [
        (square_id or round_id).upper()
        for square_id, round_id in _CITATION_RE.findall(text or "")
    ]


def validate_citations(answer: str, sources: dict):
    """
    Vérifie l'existence des identifiants et exige une citation
    sur chaque ligne factuelle.

    Cette validation vérifie la forme et l'existence des sources,
    pas l'équivalence sémantique entre une phrase et son passage source.
    """

    answer = answer or ""
    sources = {
        key.upper(): value
        for key, value in (sources or {}).items()
    }

    cited_ids = _extract_citations(answer)

    valid_ids = list(dict.fromkeys(
        cid for cid in cited_ids if cid in sources
    ))

    invalid_ids = list(dict.fromkeys(
        cid for cid in cited_ids if cid not in sources
    ))

    lines = [
        line.strip()
        for line in answer.splitlines()
        if line.strip()
    ]

    uncited_lines = []

    for line in lines:

        if line.startswith("#") or line in {"---", "***", "___"}:
            continue

        if line.endswith(":") and not re.search(
            r"\[(?:D|SQL|W)\d+\]", line, re.IGNORECASE
        ):
            continue

        line_citations = _extract_citations(line)

        if not line_citations:
            uncited_lines.append(line)
            continue

        if not any(cid in sources for cid in line_citations):
            uncited_lines.append(line)

    has_citations = bool(cited_ids)
    all_ids_valid = not invalid_ids
    all_lines_cited = not uncited_lines

    if not sources:
        is_valid = not has_citations and not uncited_lines
    else:
        is_valid = (
            has_citations
            and all_ids_valid
            and all_lines_cited
        )

    return {
        "valid_ids": valid_ids,
        "invalid_ids": invalid_ids,
        "uncited_lines": uncited_lines,
        "has_citations": has_citations,
        "all_ids_valid": all_ids_valid,
        "all_lines_cited": all_lines_cited,
        "is_valid": is_valid,
        "no_citable_sources": not bool(sources),
    }


# ============================================================
# 5. NETTOYAGE DES CITATIONS
# ============================================================

def sanitize_citations(answer: str, sources: dict):
    """
    Supprime les identifiants inventés et déduplique
    les citations par ligne.
    """

    sources = {
        key.upper(): value
        for key, value in (sources or {}).items()
    }

    text = answer or ""

    text = re.sub(
        r"\((D\d+|SQL\d+|W\d+)(?:\s*,\s*page\s*\d+)?\)",
        r"[\1]",
        text,
        flags=re.IGNORECASE,
    )

    def clean_line(line: str):
        seen = set()

        def replace(match):
            citation_id = match.group(1).upper()

            if citation_id not in sources or citation_id in seen:
                return ""

            seen.add(citation_id)
            return f"[{citation_id}]"

        line = re.sub(
            r"\[(D\d+|SQL\d+|W\d+)\]",
            replace,
            line,
            flags=re.IGNORECASE,
        )

        line = re.sub(r"[ \t]{2,}", " ", line)

        return line.rstrip()

    return "\n".join(
        clean_line(line)
        for line in text.splitlines()
    ).strip()


# ============================================================
# 6. FORMATAGE FINAL DES SOURCES
# ============================================================

def format_sources(answer: str, sources: dict):
    """Nettoie les citations et convertit les IDs en références lisibles."""

    sources = {
        key.upper(): value
        for key, value in (sources or {}).items()
    }

    formatted_answer = sanitize_citations(answer, sources)

    validation = validate_citations(
        formatted_answer,
        sources,
    )

    for citation_id in validation["valid_ids"]:

        metadata = sources.get(citation_id, {})
        kind = metadata.get("kind")

        if kind == "web":

            title = metadata.get("source", "Source Web")
            url = metadata.get("url", "")

            if url:
                reference = f"[Source Web : {title}]({url})"
            else:
                reference = f"[Source Web : {title}]"

        elif kind == "document":

            page = metadata.get("page")
            page_label = page if page is not None else "non précisée"

            reference = (
                f"[Source : {metadata.get('source', 'Inconnue')}, "
                f"page {page_label}]"
            )

        elif kind == "sql":

            source = metadata.get(
                "source",
                "Base de données médicale NeuroMind AI",
            )

            reference = f"[Base SQL : {source}]"

        else:
            continue

        formatted_answer = re.sub(
            rf"\[{re.escape(citation_id)}\]",
            lambda _match, value=reference: value,
            formatted_answer,
        )

    return formatted_answer, validation
