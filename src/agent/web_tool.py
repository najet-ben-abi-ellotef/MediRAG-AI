"""Recherche Web pour NeuroMind AI (résultats externes, avec URL)."""
import json
from langchain_core.tools import tool


@tool("search_medical_web")
def search_medical_web(query: str) -> str:
    """Recherche sur le Web des informations médicales externes et récentes.

    À utiliser pour les recommandations récentes, nouvelles publications,
    mises à jour officielles ou informations absentes/à actualiser du corpus.
    Retourne titres, extraits, URLs et noms de domaines.
    """
    if not isinstance(query, str) or not query.strip():
        return json.dumps({"success": False, "error": "La requête Web est vide.", "results": []}, ensure_ascii=False)
    try:
        from ddgs import DDGS
        raw = DDGS().text(query.strip(), max_results=5, safesearch="moderate")
        results = []
        for item in raw or []:
            url = item.get("href") or item.get("url")
            title = item.get("title")
            body = item.get("body") or item.get("snippet")
            if url and (title or body):
                results.append({"title": title or "Résultat Web", "url": url,
                                "snippet": body or "", "source": url.split('/')[2] if '//' in url else url})
        return json.dumps({"success": True, "query": query, "retrieved_count": len(results),
                           "results": results}, ensure_ascii=False)
    except Exception as exc:
        return json.dumps({"success": False, "error": str(exc), "results": []}, ensure_ascii=False)
