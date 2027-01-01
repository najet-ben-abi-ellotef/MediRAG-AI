from typing import Annotated
import json
import re

from typing_extensions import TypedDict, NotRequired
from langchain_core.messages import (
    SystemMessage,
    HumanMessage,
    ToolMessage,
    AIMessage,
)
from langchain_ollama import ChatOllama
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

from src.agent.document_tool import search_medical_documents
from src.agent.sql_tool import search_medical_database
from src.agent.web_tool import search_medical_web
from src.agent.context_builder import (
    build_context,
    build_sql_context,
    validate_citations,
    format_sources,
    build_web_context,
)


def _tool_result_to_text(result) -> str:
    """Convertit un résultat d’outil en JSON texte sans perdre les dictionnaires."""
    if isinstance(result, str):
        return result
    try:
        return json.dumps(result, ensure_ascii=False)
    except (TypeError, ValueError):
        return str(result)


def _is_heading_only(line: str) -> bool:
    """Les titres Markdown seuls ne sont pas des affirmations factuelles."""
    value = (line or "").strip()
    if not value:
        return True
    if re.match(r"^#{1,6}\s+.+$", value):
        return True
    if re.fullmatch(r"\*\*[^*]+\*\*", value):
        return True
    if re.fullmatch(r"__[^_]+__", value):
        return True
    return False


def _validate_response(answer: str, sources: dict) -> dict:
    """Valide les citations en exemptant uniquement les titres isolés."""
    validation = validate_citations(answer, sources)
    uncited = [
        line for line in validation.get("uncited_lines", [])
        if not _is_heading_only(line)
    ]
    validation["uncited_lines"] = uncited
    validation["is_valid"] = (
        not validation.get("invalid_ids")
        and not uncited
        and bool(sources)
    )
    return validation


def _extract_pdf_passages(document_context: str) -> dict:
    """Extrait les passages [D#] du contexte préparé."""
    pattern = re.compile(
        r"(?ms)^\[(D\d+)\]\s*\n.*?Contenu\s*:\s*"
        r"(.*?)(?=^\[D\d+\]|\Z)"
    )
    return {
        citation_id: content.lower()
        for citation_id, content in pattern.findall(document_context or "")
    }




def _augment_substance_retrieval(question: str, primary_result):
    """Ajoute une recherche ciblée OMS 2026 sur l'alcool pour les questions tabac/alcool."""
    q = (question or "").lower()
    asks_substances = any(term in q for term in (
        "tabac", "tabagisme", "tobacco", "smoking", "alcool", "alcohol",
    ))
    if not asks_substances:
        return primary_result

    try:
        primary = json.loads(_tool_result_to_text(primary_result))
    except (TypeError, json.JSONDecodeError):
        return primary_result
    if not isinstance(primary, dict) or not primary.get("success"):
        primary = {"success": True, "results": []}

    targeted_question = (
        "WHO 2026 guideline recommendation for adults with normal cognition or "
        "mild cognitive impairment: interventions to reduce or stop hazardous "
        "and harmful drinking, alcohol dependence support, strength of "
        "recommendation conditional, certainty of evidence moderate. "
        "Retrieve the exact recommendation passage from the WHO 2026 PDF, "
        "especially page 6."
    )
    print("\n===== RECHERCHE OMS CIBLEE : ALCOOL (Q5) =====")
    secondary_raw = search_medical_documents.invoke({"question": targeted_question})
    try:
        secondary = json.loads(_tool_result_to_text(secondary_raw))
    except (TypeError, json.JSONDecodeError):
        print("Recherche alcool ciblée : résultat JSON illisible.")
        return primary_result

    if not isinstance(secondary, dict) or not secondary.get("success"):
        print("Recherche alcool ciblée : aucun résultat exploitable.")
        return primary_result

    merged = []
    seen = set()
    for item in (primary.get("results", []) or []) + (secondary.get("results", []) or []):
        if not isinstance(item, dict):
            continue
        key = (
            str(item.get("source", "")).lower(),
            str(item.get("page", "")).lower(),
            " ".join(str(item.get("content", "")).lower().split()),
        )
        if key in seen:
            continue
        seen.add(key)
        merged.append(item)

    primary["results"] = merged
    primary["retrieved_count"] = len(merged)
    primary["question"] = question
    print("Passages après fusion Q5 :", len(merged))
    for item in secondary.get("results", []) or []:
        content = " ".join(str(item.get("content", "")).lower().split())
        if ("hazardous" in content or "harmful drinking" in content or "alcohol" in content):
            print("Passage alcool candidat | source:", item.get("source"), "| page:", item.get("page"))
    return json.dumps(primary, ensure_ascii=False)

def _build_document_risk_answer(question: str, document_context: str):
    """Réponse déterministe aux questions de facteurs de risque à partir des passages PDF."""
    q = (question or "").lower()
    risk_terms = (
        "facteur de risque", "facteurs de risque", "risk factor",
        "risk factors", "modifiable", "risque modifiable",
    )
    if not any(term in q for term in risk_terms):
        return None

    passages = _extract_pdf_passages(document_context)
    if not passages:
        return None

    # Les variantes sont choisies pour éviter de confondre risque et protection.
    factors = [
        ("Inactivité physique", ("physical inactivity", "physical inactiv")),
        ("Obésité", ("obesity",)),
        ("Alimentation déséquilibrée", ("unbalanced diets", "unbalanced diet")),
        ("Tabagisme", ("tobacco use", "tobacco", "smoking")),
        ("Usage nocif de l’alcool", ("harmful use of alcohol",)),
        ("Diabète", ("diabetes mellitus", "diabetes")),
        ("Hypertension à l’âge moyen", ("mid-life hypertension", "midlife hypertension")),
        ("Isolement social", ("social isolation",)),
        ("Faible niveau d’instruction", ("low educational attainment", "low educational level")),
        ("Inactivité cognitive", ("cognitive inactivity",)),
        ("Dépression à l’âge moyen", ("mid-life depression", "midlife depression")),
    ]

    lines = []
    for label, variants in factors:
        matching_ids = [
            citation_id for citation_id, content in passages.items()
            if any(term in content for term in variants)
        ]
        if matching_ids:
            citations = " ".join(f"[{cid}]" for cid in matching_ids[:2])
            lines.append(f"- {label} {citations}")

    if not lines:
        return None

    return (
        "Les facteurs de risque modifiables explicitement mentionnés dans "
        "les passages récupérés sont :\n"
        + "\n".join(lines)
    )



def _build_cross_source_risk_answer(
    question: str,
    sql_rows: list,
    document_context: str,
):
    """Construit l'intersection des facteurs réellement présents en SQL et PDF."""
    q = (question or "").lower()
    asks_both = (
        any(term in q for term in ("à la fois", "a la fois", "both", "commun"))
        and any(term in q for term in ("document", "pdf", "sql", "base"))
    )
    if not asks_both:
        return None

    pdf_passages = _extract_pdf_passages(document_context)
    if not pdf_passages or not sql_rows:
        return None

    factors = [
        ("hypertension", ("hypertension", "hypertension artérielle", "high blood pressure")),
        ("diabète", ("diabetes", "diabète", "diabete")),
        ("obésité", ("obesity", "obésité", "obesite")),
        ("inactivité physique", ("physical inactivity", "physical inactiv", "inactivité physique")),
        ("tabagisme", ("tobacco use", "tobacco", "tabagisme", "smoking")),
        ("usage nocif de l’alcool", ("harmful use of alcohol", "alcohol use", "usage nocif de l'alcool")),
        ("isolement social", ("social isolation", "isolement social")),
        ("faible niveau d’instruction", ("low educational attainment", "low education", "faible niveau d'instruction")),
        ("inactivité cognitive", ("cognitive inactivity", "inactivité cognitive")),
        ("dépression à l’âge moyen", ("mid-life depression", "midlife depression", "dépression à l'âge moyen")),
        ("dyslipidémie", ("dyslipidemia", "dyslipidaemia", "dyslipidémie")),
        ("obésité abdominale", ("abdominal obesity", "obésité abdominale")),
    ]

    pdf_text_by_id = pdf_passages
    sql_text_by_id = {}
    for index, row in enumerate(sql_rows, start=1):
        row_text = " ".join(
            str(row.get(key) or "")
            for key in ("content", "evidence_quote", "category", "subject", "related_concept", "relation")
        ).lower()
        if row_text:
            sql_text_by_id[f"SQL{index}"] = row_text

    results = []
    for label, variants in factors:
        pdf_ids = [
            cid for cid, content in pdf_text_by_id.items()
            if any(term in content for term in variants)
        ]
        sql_ids = [
            cid for cid, content in sql_text_by_id.items()
            if any(term in content for term in variants)
        ]
        if pdf_ids and sql_ids:
            # Une citation PDF et une citation SQL suffisent à établir la présence
            # dans les deux corpus, sans prétendre à une causalité supplémentaire.
            results.append(
                f"- {label} : présent dans les deux sources "
                f"[{pdf_ids[0]}] [{sql_ids[0]}]."
            )

    if not results:
        # L'absence de correspondance dans les passages récupérés ne prouve
        # pas l'absence du facteur dans les deux corpus.
        return None

    return (
        "Facteurs retrouvés dans les deux corpus (présence textuelle, "
        "sans conclure à une causalité supplémentaire) :\n"
        + "\n".join(results)
    )


# ============================================================
# 1. LIMITES DE SECURITE
# ============================================================

MAX_TOOL_ROUNDS = 3
MAX_REFLECTION_ATTEMPTS = 1


# ============================================================
# 2. ETAT DE L'AGENT
# ============================================================

class AgentState(TypedDict):
    messages: Annotated[list, add_messages]
    context: NotRequired[str]
    sources: NotRequired[dict]
    citation_validation: NotRequired[dict]
    reflection_attempts: NotRequired[int]
    tool_rounds: NotRequired[int]
    direct_sql_done: NotRequired[bool]
    direct_sql_answer: NotRequired[str]
    hybrid_done: NotRequired[bool]
    hybrid_sql_answer: NotRequired[str]
    hybrid_has_document_sources: NotRequired[bool]
    hybrid_has_sql_sources: NotRequired[bool]
    deterministic_answer: NotRequired[str]


# ============================================================
# 3. CONFIGURATION DU LLM ET DES TOOLS
# ============================================================

tools = [
    search_medical_documents,
    search_medical_database,
    search_medical_web,
]

llm = ChatOllama(
    model="qwen2.5:3b",
    temperature=0,
    num_predict=550,
    num_ctx=4096,
)

llm_with_tools = llm.bind_tools(tools)


# ============================================================
# 4. NODE : ASSISTANT
# ============================================================


def detect_tool_route(question: str) -> str:

    """Routage déterministe des demandes SQL, PDF et Web."""

    q = (question or "").lower()



    sql_terms = (

        "combien", "nombre de", "total", "compte", "compter",

        "statistique", "statistiques", "moyenne", "maximum", "minimum",

        "classement", "répartition", "repartition", "regrouper",

        "par document", "par fichier", "chaque document",

        "chaque fichier", "dans la base", "base de données",

        "base de donnees", "enregistrés", "enregistres",

        "enregistrées", "enregistrees", "nombre de faits",

        "faits médicaux", "faits medicaux", "documents pdf"

    )



    document_terms = (

        "explique", "expliquer", "décris", "decris", "décrire",

        "symptôme", "symptomes", "symptômes",

        "recommandation", "recommandations", "recommandent",

        "recommande", "cause", "causes", "mécanisme", "mecanisme",

        "prise en charge", "diagnostic", "prévention", "prevention",

        "traitement", "signes cliniques",

        "réduire le risque", "reduction du risque",

        "risque de démence", "risque de demence",

        "facteur de risque", "facteurs de risque",

        "modifiable", "selon le document", "selon les documents",

        "selon le pdf", "selon l'oms", "who global action plan"

    )



    recent_terms = (

        "dernier", "dernière", "dernières", "derniers",

        "latest", "current", "currently", "actuellement",

        "actuelle", "actuelles", "récent", "récente",

        "récents", "récentes", "recent", "updated",

        "mise à jour", "à jour", "en 2026"

    )



    official_terms = (

        "officiel", "officielle", "officielles",

        "officiels", "oms", "who",

        "organisation mondiale de la santé"

    )



    wants_sql = any(term in q for term in sql_terms)

    wants_documents = any(term in q for term in document_terms)



    asks_recent = any(term in q for term in recent_terms)



    asks_official_recommendations = (

        any(term in q for term in ("recommandation", "recommendation"))

        and any(term in q for term in official_terms)

    )



    # Recommandations OMS 2026 disponibles dans le corpus PDF local.

    asks_local_who_2026 = (

        "2026" in q

        and any(term in q for term in (

            "oms", "who",

            "organisation mondiale de la santé"

        ))

        and any(term in q for term in (

            "recommandation", "recommendation",

            "activité physique", "activite physique",

            "stimulation cognitive",

            "entraînement cognitif", "entrainement cognitif",

            "diabète", "diabete", "diabetes",

            "hypertension", "tension artérielle",

            "tension arterielle", "blood pressure",
            "pollution", "air pollution", "ambient air",
            "household air", "pm2.5", "pm10",

            "tabac", "tabagisme", "tobacco",

            "alcool", "alcohol",

            "social activity", "interventions sociales"

        ))

    )



    # Les recommandations OMS 2026 sont recherchées dans les PDF locaux.

    if asks_local_who_2026 and not wants_sql:

        return "documents"



    wants_web = asks_recent or asks_official_recommendations



    if wants_web:

        return "both"



    if wants_sql and wants_documents:

        return "both"



    if wants_sql:

        return "sql"



    if wants_documents:

        return "documents"



    return "auto"


def direct_sql_node(state: AgentState):
    """
    Exécute directement la requête SQL.
    Pour le comptage des faits par PDF, la requête est déterministe.
    La réponse est ensuite construite en Python, sans reformulation par Qwen.
    """
    question = ""
    for message in reversed(state["messages"]):
        if isinstance(message, HumanMessage):
            question = str(message.content)
            break

    q = question.lower()
    asks_facts_per_document = (
        ("fait" in q or "facts" in q)
        and any(term in q for term in ("document", "fichier", "pdf"))
        and any(term in q for term in (
            "chaque", "par", "nombre", "combien", "compte", "affiche", "liste"
        ))
    )

    if asks_facts_per_document:
        sql_query = """
        SELECT
            d.filename,
            COUNT(k.id) AS fact_count
        FROM documents AS d
        LEFT JOIN knowledge_facts AS k
            ON k.document_id = d.id
        GROUP BY d.id, d.filename
        ORDER BY fact_count DESC
        """
        print("\\n===== SQL TEMPLATE : FAITS PAR DOCUMENT =====")
    else:
        sql_generation_prompt = SystemMessage(
            content=(
                "Tu es un générateur SQL pour la base SQLite NeuroMind AI. "
                "Génère une seule requête SQL en lecture seule pour répondre "
                "à la question. Retourne UNIQUEMENT le SQL, sans explication "
                "ni bloc Markdown. "
                "Schéma exact : "
                "documents(id, filename, language, publication_year, total_pages, document_type); "
                "knowledge_facts(id, subject_concept_id, related_concept_id, relation, "
                "category, content, document_id, source_page, evidence_type, evidence_quote); "
                "medical_concepts(id, name, concept_type, description, language). "
                "Relation : knowledge_facts.document_id = documents.id. "
                "Valeurs possibles de documents.language : 'fr' ou 'en'. "
                "Le mot PDF désigne le type de fichier, PAS une valeur de language. "
                "Ne filtre jamais language avec 'PDF'. "
                "N'utilise que SELECT ou WITH ... SELECT. "
                "N'invente aucune table, colonne ou valeur."
            )
        )
        print("\\n===== GENERATION SQL DIRECTE =====")
        generated = llm.invoke([
            sql_generation_prompt,
            HumanMessage(content=question)
        ])
        sql_query = str(generated.content).strip()

    print("SQL exécuté :")
    print(sql_query)

    tool_result = search_medical_database.invoke({"sql_query": sql_query})

    direct_tool_message = ToolMessage(
        content=_tool_result_to_text(tool_result),
        tool_call_id="direct_sql_call",
        name="search_medical_database"
    )

    # Construire la réponse depuis les données SQL réelles, sans LLM.
    try:
        parsed_result = (
            tool_result if isinstance(tool_result, dict)
            else json.loads(str(tool_result))
        )
    except (TypeError, json.JSONDecodeError):
        parsed_result = {
            "success": False,
            "error": "Résultat SQL illisible."
        }

    answer_lines = []
    if not parsed_result.get("success"):
        answer_lines.append(
            "La recherche SQL a échoué : "
            + str(parsed_result.get("error", "Erreur inconnue."))
        )
    else:
        rows = parsed_result.get("results", [])
        if not rows:
            answer_lines.append("La requête SQL n'a retourné aucun résultat.")
        else:
            answer_lines.append(
                "Voici les résultats obtenus dans la base de données :"
            )
            for index, row in enumerate(rows, start=1):
                filename = (
                    row.get("filename")
                    or row.get("source")
                    or row.get("document")
                )
                fact_count = row.get("fact_count")
                if filename is not None and fact_count is not None:
                    answer_lines.append(
                        f"[SQL{index}] **{filename}** : "
                        f"**{fact_count}** faits médicaux."
                    )
                else:
                    fields = " ; ".join(
                        f"{key} : {value}" for key, value in row.items()
                    )

                   # Chaque résultat SQL doit avoir sa propre citation.
                    answer_lines.append(f"{fields} [SQL{index}]")

            if parsed_result.get("truncated"):
                answer_lines.append(
                    "Attention : les résultats sont tronqués par la limite du SQL Tool."
                )

    direct_sql_answer = "\n\n".join(answer_lines)

    return {
        "messages": [direct_tool_message],
        "direct_sql_done": True,
        "direct_sql_answer": direct_sql_answer,
        "tool_rounds": state.get("tool_rounds", 0) + 1
    }


def direct_document_node(state: AgentState):
    """
    Recherche uniquement dans les PDF pour une question documentaire.
    Aucun appel SQL ni Web n'est effectué dans cette branche.
    """
    question = ""
    for message in reversed(state["messages"]):
        if isinstance(message, HumanMessage):
            question = str(message.content)
            break

    print("\\n===== ROUTAGE INITIAL : DOCUMENTS UNIQUEMENT =====")
    document_raw = search_medical_documents.invoke({"question": question})
    document_raw = _augment_substance_retrieval(question, document_raw)
    prepared = build_context(
        _tool_result_to_text(document_raw)
    )

    document_tool_message = ToolMessage(
        content=prepared.get("context", ""),
        tool_call_id="direct_document_call",
        name="search_medical_documents"
    )

    print("Sources PDF récupérées :", len(prepared.get("sources", {})))
    deterministic_answer = _build_document_risk_answer(
        question=question,
        document_context=prepared.get("context", ""),
    )

    if not deterministic_answer:
        deterministic_answer = _build_who_recommendations_answer(
            question=question,
            document_context=prepared.get("context", ""),
            document_sources=prepared.get("sources", {}),
        )

    if deterministic_answer:
        print("\\n===== REPONSE DOCUMENTAIRE DETERMINISTE =====")
    return {
        "messages": [document_tool_message],
        "context": prepared.get("context", ""),
        "sources": prepared.get("sources", {}),
        "deterministic_answer": deterministic_answer or "",
        "tool_rounds": state.get("tool_rounds", 0) + 1
    }



def select_sources_for_question(question: str) -> dict:
    """Détermine si une recherche Web est nécessaire."""
    q = question.lower()

    recent_terms = (
        "dernier", "dernière", "dernières", "derniers",
        "latest", "current", "currently", "actuellement",
        "actuelle", "actuelles", "récent", "récente",
        "récents", "récentes", "recent", "updated",
        "mise à jour", "à jour", "en 2026"
    )

    official_terms = (
        "oms", "who", "officiel", "officielle",
        "officielles", "officiels",
        "organisation mondiale de la santé"
    )

    asks_recent = any(term in q for term in recent_terms)

    asks_official_recommendations = (
        any(term in q for term in ("recommandation", "recommendation"))
        and any(term in q for term in official_terms)
    )

    # Recherche Web obligatoire pour les informations récentes
    # ou les recommandations officielles.
    if asks_recent or asks_official_recommendations:
        print("\n===== RECHERCHE WEB OBLIGATOIRE =====")
        return {"web": True, "query": question}

    # Sinon, demander au LLM de décider.
    prompt = SystemMessage(content=(
        "Tu es un routeur de sources. Décide si une recherche Web est nécessaire. "
        "Web=true seulement si la question demande explicitement une information "
        "actuelle/récente, une mise à jour, une actualité, une recommandation "
        "officielle récente ou une comparaison avec des informations externes. "
        "Pour une question générale répondable par le corpus médical local, "
        "Web=false. Retourne uniquement JSON : "
        "{\"web\": true/false, \"query\": \"requête de recherche\"}. "
        "Ne réponds pas à la question."
    ))

    try:
        response = llm.invoke([
            prompt,
            HumanMessage(content=question)
        ])

        raw = str(response.content).strip()
        match = re.search(r"\{.*?\}", raw, flags=re.DOTALL)
        decision = json.loads(match.group(0)) if match else {}

        use_web = decision.get("web") is True
        query = str(decision.get("query") or question).strip()

        return {
            "web": use_web,
            "query": query or question
        }

    except Exception as exc:
        print("Routeur Web indisponible, Web désactivé :", exc)
        return {"web": False, "query": question}




def _build_protective_factors_answer(question: str, sql_rows: list):
    """
    Réponse déterministe aux questions sur les facteurs protecteurs.
    Les citations SQL suivent l'ordre des lignes retournées par build_sql_context.
    Les recommandations conditionnelles sont séparées des mesures explicitement
    qualifiées de protectrices dans le plan OMS.
    """
    q = (question or "").lower()
    protective_terms = (
        "protecteur", "protectrice", "protecteurs", "protection",
        "protective factor", "protective factors",
    )
    if not any(term in q for term in protective_terms):
        return None

    explicit = []
    recommendations = []
    seen = set()

    for index, row in enumerate(sql_rows or [], start=1):
        content = str(row.get("content") or row.get("evidence_quote") or "")
        low = content.lower().strip()
        if not low or low in seen:
            continue
        seen.add(low)
        cid = f"SQL{index}"
        filename = str(row.get("filename") or "document OMS")
        page = row.get("source_page")
        source_label = f" ({filename}, p. {page})" if page else f" ({filename})"

        if "measures are protective" in low or (
            "protective and can reduce the risk" in low
        ):
            explicit.append(
                "Le plan mondial de l’OMS présente comme mesures protectrices "
                "la réduction de l’inactivité physique et de l’obésité, l’arrêt "
                "du tabac et de l’usage nocif de l’alcool, ainsi que la prévention "
                "et la prise en charge du diabète et de l’hypertension "
                f"{source_label} [{cid}]."
            )
        elif "engagement in cognitive stimulation" in low:
            recommendations.append(
                f"La stimulation cognitive peut être encouragée{source_label} [{cid}]."
            )
        elif "cognitive training may be offered" in low:
            recommendations.append(
                "L’entraînement cognitif peut être proposé aux personnes âgées "
                "ayant une cognition normale ou un trouble cognitif léger "
                f"{source_label} [{cid}]."
            )
        elif "social activity interventions" in low:
            recommendations.append(
                "Les interventions favorisant les activités sociales peuvent "
                "être recommandées aux adultes ayant une cognition normale "
                f"[{cid}]."
            )
        elif "physical activity should be recommended" in low:
            recommendations.append(
                f"L’activité physique devrait être recommandée aux adultes ayant une cognition normale{source_label} [{cid}]."
            )
        elif "physical activity may be recommended" in low:
            recommendations.append(
                "L’activité physique peut être recommandée aux adultes présentant "
                f"un trouble cognitif léger{source_label} [{cid}]."
            )
        elif "reducing exposure to ambient air pollution" in low:
            recommendations.append(
                "La réduction de l’exposition à la pollution de l’air ambiant, "
                "notamment aux PM2.5, pourrait réduire le risque ou l’incidence "
                f"du déclin cognitif et/ou de la démence{source_label} [{cid}]."
            )
        elif "reducing exposure to household air pollution" in low:
            recommendations.append(
                "La réduction de l’exposition à la pollution de l’air domestique "
                f"pourrait réduire le risque ou l’incidence{source_label} [{cid}]."
            )

    if not explicit and not recommendations:
        return None

    lines = []
    if explicit:
        lines.append("Mesures explicitement qualifiées de protectrices :")
        lines.extend(f"- {item}" for item in explicit)
    if recommendations:
        if explicit:
            lines.append("")
        lines.append("Recommandations de prévention distinctes :")
        lines.extend(f"- {item}" for item in recommendations)

    return "\n".join(lines)


def _build_inventory_prevention_answer(question: str, inventory_rows: list, fact_rows: list):
    """Construit une réponse déterministe pour les demandes combinant inventaire et prévention.

    Les citations sont attribuées à la ligne SQL exacte qui porte le fait ;
    le LLM n'a donc pas à inventer ni à répartir les identifiants.
    Retourne None si la question ne correspond pas à ce cas précis.
    """
    q = (question or "").lower()
    asks_inventory = any(term in q for term in (
        "documents disponibles", "documents dans la base", "documents présents",
        "documents presents", "quels documents", "liste des documents"
    ))
    asks_prevention = any(term in q for term in (
        "recommand", "réduire le risque", "reduire le risque", "prévention",
        "prevention", "diminuer le risque", "risque de démence", "risque de demence"
    ))
    if not (asks_inventory and asks_prevention):
        return None

    lines = ["La base contient les documents suivants :"]
    for i, doc in enumerate(inventory_rows or [], start=1):
        citation_id = f"SQL{len(fact_rows or []) + i}"
        filename = doc.get("filename") or "Nom non renseigné"
        language = doc.get("language") or "non précisée"
        year = doc.get("publication_year") or "non précisée"
        pages = doc.get("total_pages") or "non précisées"
        lines.append(
            f"- {filename} (langue : {language}, année : {year}, pages : {pages}) [{citation_id}]"
        )

    fact_citations = []
    for i, row in enumerate(fact_rows or [], start=1):
        fact_citations.append((row, f"SQL{i}"))

    recommendations = []
    risk_factors = []
    limitations = []
    seen_facts = set()

    for row, cid in fact_citations:
        content = str(row.get("content") or row.get("evidence_quote") or "")
        text = content.lower().strip()
        if not text or text in seen_facts:
            continue
        seen_facts.add(text)

        if "ambient air pollution" in text or "pm2.5" in text:
            recommendations.append(
                f"Réduire l’exposition à la pollution de l’air ambiant, notamment aux particules fines PM2.5 [{cid}]."
            )
        elif "household air pollution" in text:
            recommendations.append(
                f"Réduire l’exposition à la pollution de l’air domestique [{cid}]."
            )
        elif "reduction of physical inactivity and obesity" in text:
            recommendations.append(
                f"Les mesures présentées comme protectrices comprennent la réduction de l’inactivité physique et de l’obésité, l’arrêt du tabac et de l’usage nocif de l’alcool, ainsi que la prévention et la prise en charge du diabète et de l’hypertension [{cid}]."
            )
        elif "physical activity may be recommended to adults with mild cognitive impairment" in text:
            recommendations.append(
                f"Une activité physique peut être recommandée aux adultes présentant un trouble cognitif léger pour réduire le risque de déclin cognitif [{cid}]."
            )
        elif "social isolation" in text and "low educational attainment" in text:
            risk_factors.append(
                f"Les facteurs de risque potentiellement modifiables plus spécifiques à la démence mentionnés dans la base sont l’isolement social, le faible niveau d’instruction, l’inactivité cognitive et la dépression à l’âge moyen [{cid}]."
            )
        elif "mid-life hypertension" in text:
            risk_factors.append(
                f"L’hypertension à l’âge moyen est également citée comme facteur de risque potentiellement modifiable [{cid}]."
            )
        elif "insufficient evidence to recommend specific interventions after traumatic brain injury" in text:
            limitations.append(
                f"Pour les suites d’un traumatisme crânien, la source indique que les preuves sont actuellement insuffisantes pour recommander une intervention spécifique visant à réduire le risque de déclin cognitif ou de démence [{cid}]."
            )
        elif "structural and sociocultural factors" in text:
            recommendations.append(
                f"La réduction du risque ne dépend pas uniquement des comportements individuels : les facteurs liés au système de santé et au contexte structurel et socioculturel nécessitent aussi des actions adaptées [{cid}]."
            )
        elif "multisectoral" in text and "risk factors for dementia" in text:
            recommendations.append(
                f"Le plan de l’OMS préconise des interventions multisectorielles fondées sur des données probantes pour réduire les facteurs de risque modifiables [{cid}]."
            )

    if recommendations:
        lines.extend(["", "Recommandations et mesures de prévention présentes dans les faits SQL :"])
        lines.extend(f"- {item}" for item in recommendations)
    if risk_factors:
        lines.extend(["", "Facteurs de risque mentionnés (à distinguer des recommandations) :"])
        lines.extend(f"- {item}" for item in risk_factors)
    if limitations:
        lines.extend(["", "Limite signalée par les sources :"])
        lines.extend(f"- {item}" for item in limitations)

    return "\n".join(lines)


def hybrid_retrieval_node(state: AgentState):
    """
    Exécute SQL et Document Tool.
    SQL récupère les faits médicaux structurés avec leur provenance.
    Le Document Tool récupère les passages PDF complémentaires.
    """

    question = ""

    for message in reversed(state["messages"]):
        if isinstance(message, HumanMessage):
            question = str(message.content)
            break

    print("\n===== ROUTAGE HYBRIDE : SQL + DOCUMENTS =====")

    # ========================================================
    # 1. RECHERCHE SQL CIBLEE SUR LA QUESTION
    # ========================================================

    q_lower = question.lower()
    protective_terms = (
        "protecteur", "protectrice", "protecteurs", "protection",
        "facteurs protecteurs", "cognitive protection", "protective factor",
        "protective factors", "contre le déclin cognitif",
        "contre le declin cognitif"
    )
    is_protective_question = any(term in q_lower for term in protective_terms)

    risk_terms = (
        "risque", "risk", "prévention", "prevention", "prévenir", "prevent",
        "réduire le risque", "reduce the risk", "modifiable", "facteur de risque",
        "risk factor", "factors"
    )
    is_risk_question = any(term in q_lower for term in risk_terms)

    # Les facteurs protecteurs sont interrogés séparément : dans la base,
    # plusieurs faits pertinents sont classés "recommendation" et ne contiennent
    # pas nécessairement les mots "dementia" ou "cognitive decline".
    if is_protective_question:
        sql_query = """
        SELECT
            d.filename AS filename,
            d.language AS language,
            d.publication_year AS publication_year,
            subject.name AS subject,
            related.name AS related_concept,
            k.relation AS relation,
            k.category AS category,
            k.content AS content,
            k.evidence_type AS evidence_type,
            k.evidence_quote AS evidence_quote,
            k.source_page AS source_page
        FROM knowledge_facts AS k
        JOIN documents AS d ON d.id = k.document_id
        LEFT JOIN medical_concepts AS subject
            ON subject.id = k.subject_concept_id
        LEFT JOIN medical_concepts AS related
            ON related.id = k.related_concept_id
        WHERE k.category IN ('prevention', 'recommendation', 'risk_factor')
          AND (
              LOWER(COALESCE(k.content, '')) LIKE '%protective%'
              OR LOWER(COALESCE(k.content, '')) LIKE '%social participation%'
              OR LOWER(COALESCE(k.content, '')) LIKE '%cognitive stimulation%'
              OR LOWER(COALESCE(k.content, '')) LIKE '%cognitive training%'
              OR LOWER(COALESCE(k.content, '')) LIKE '%lifelong learning%'
              OR LOWER(COALESCE(k.content, '')) LIKE '%physical activity%'
              OR LOWER(COALESCE(k.content, '')) LIKE '%physical inactivity%'
              OR LOWER(COALESCE(k.content, '')) LIKE '%air pollution%'
              OR LOWER(COALESCE(k.content, '')) LIKE '%reduction of physical inactivity%'
              OR LOWER(COALESCE(k.content, '')) LIKE '%obesity%'
              OR LOWER(COALESCE(k.content, '')) LIKE '%tobacco%'
              OR LOWER(COALESCE(k.content, '')) LIKE '%harmful use of alcohol%'
              OR LOWER(COALESCE(k.content, '')) LIKE '%diabetes%'
              OR LOWER(COALESCE(k.content, '')) LIKE '%hypertension%'
          )
        GROUP BY
            d.filename, d.language, d.publication_year,
            subject.name, related.name, k.relation, k.category,
            k.content, k.evidence_type, k.evidence_quote, k.source_page
        ORDER BY
            CASE
                WHEN LOWER(COALESCE(k.content, '')) LIKE '%measures are protective%'
                  OR LOWER(COALESCE(k.content, '')) LIKE '%protective and can reduce the risk%'
                THEN 0
                WHEN LOWER(COALESCE(k.content, '')) LIKE '%social participation%'
                  OR LOWER(COALESCE(k.content, '')) LIKE '%cognitive stimulation%'
                  OR LOWER(COALESCE(k.content, '')) LIKE '%cognitive training%'
                THEN 1
                ELSE 2
            END,
            d.publication_year DESC, d.filename, k.source_page
        LIMIT 50
        """
        print("\\n===== SQL DETERMINISTE : FACTEURS PROTECTEURS + RECOMMANDATIONS =====")
    # Pour les questions de risque, inclure aussi "recommendation" :
    # les données OMS ne sont pas toujours classées dans une seule catégorie.
    elif is_risk_question:
        sql_query = """
        SELECT
            d.filename AS filename,
            d.language AS language,
            d.publication_year AS publication_year,
            subject.name AS subject,
            related.name AS related_concept,
            k.relation AS relation,
            k.category AS category,
            k.content AS content,
            k.evidence_type AS evidence_type,
            k.evidence_quote AS evidence_quote,
            k.source_page AS source_page
        FROM knowledge_facts AS k
        JOIN documents AS d ON d.id = k.document_id
        LEFT JOIN medical_concepts AS subject
            ON subject.id = k.subject_concept_id
        LEFT JOIN medical_concepts AS related
            ON related.id = k.related_concept_id
        WHERE k.category IN ('prevention', 'risk_factor', 'recommendation')
          AND (
              LOWER(COALESCE(k.content, '')) LIKE '%dementia%'
              OR LOWER(COALESCE(k.content, '')) LIKE '%cognitive decline%'
              OR LOWER(COALESCE(k.content, '')) LIKE '%alzheimer%'
              OR LOWER(COALESCE(k.content, '')) LIKE '%démence%'
              OR LOWER(COALESCE(k.content, '')) LIKE '%dementia risk%'
              OR d.filename LIKE '%WHO_Guidelines_Risk_Reduction_Cognitive_Decline_Dementia_2026%'
          )
          AND (
              LOWER(COALESCE(k.content, '')) LIKE '%risk%'
              OR LOWER(COALESCE(k.content, '')) LIKE '%reduce%'
              OR LOWER(COALESCE(k.content, '')) LIKE '%protective%'
              OR LOWER(COALESCE(k.content, '')) LIKE '%prévent%'
              OR LOWER(COALESCE(k.content, '')) LIKE '%risque%'
              OR LOWER(COALESCE(k.content, '')) LIKE '%rédui%'
              OR d.filename LIKE '%WHO_Guidelines_Risk_Reduction_Cognitive_Decline_Dementia_2026%'
          )
        GROUP BY
            d.filename, d.language, d.publication_year,
            subject.name, related.name, k.relation, k.category,
            k.content, k.evidence_type, k.evidence_quote, k.source_page
        ORDER BY
            CASE k.category
                WHEN 'prevention' THEN 0
                WHEN 'recommendation' THEN 1
                ELSE 2
            END,
            d.publication_year DESC, d.filename, k.source_page
        LIMIT 30
        """
        print("\\n===== SQL DETERMINISTE : PREVENTION + FACTEURS DE RISQUE =====")
    else:
        sql_generation_prompt = SystemMessage(
            content=(
                "Tu es un générateur SQL SQLite pour NeuroMind AI. "
                "Génère UNE requête SELECT en lecture seule, basée uniquement "
                "sur le schéma réel : documents(id, filename, language, "
                "publication_year, total_pages, document_type), "
                "knowledge_facts(id, subject_concept_id, related_concept_id, "
                "relation, category, content, document_id, source_page, "
                "evidence_type, evidence_quote), "
                "medical_concepts(id, name, concept_type, description, language). "
                "La langue des faits peut être française ou anglaise. "
                "Ne cherche pas une expression française exacte dans des faits anglais. "
                "Utilise LEFT JOIN pour related_concept_id car il peut être NULL. "
                "N'utilise que SELECT. Retourne uniquement le SQL."
            )
        )
        print("\\n===== GENERATION SQL CIBLEE =====")
        generated_sql = llm.invoke([
            sql_generation_prompt,
            HumanMessage(content=question)
        ])
        sql_query = str(generated_sql.content).strip()

    print("SQL exécuté :")
    print(sql_query)

    sql_raw = search_medical_database.invoke({"sql_query": sql_query})

    # Si la génération SQL échoue, on conserve l'erreur réelle : on ne fabrique
    # pas de faits de remplacement qui pourraient être hors sujet.
    sql_prepared = build_sql_context(_tool_result_to_text(sql_raw))

    try:
        sql_data = (
            json.loads(sql_raw) if isinstance(sql_raw, str) else sql_raw
        )
    except (TypeError, json.JSONDecodeError):
        sql_data = {
            "success": False,
            "error": "Résultat SQL illisible.",
            "results": []
        }

    sql_lines = ["## Faits médicaux issus de la base SQL"]
    if not sql_data.get("success"):
        sql_lines.append(
            "La recherche SQL ciblée a échoué : "
            + str(sql_data.get("error", "Erreur inconnue."))
        )
    elif not sql_data.get("results"):
        sql_lines.append(
            "Aucun fait structuré directement correspondant à la question n'a été trouvé."
        )
    else:
        sql_lines.append(
            f"{len(sql_data['results'])} fait(s) structuré(s) retourné(s). "
            "Les lignes avec identifiants [SQL1], [SQL2], etc. sont fournies au modèle."
        )
    sql_answer = "\n".join(sql_lines)
    sql_context = sql_prepared.get("context", "Aucun fait SQL disponible.")
    # L'inventaire SQL n'est nécessaire que si l'utilisateur
    # demande explicitement la liste des documents.
    inventory_terms = (
        "documents disponibles",
        "documents dans la base",
        "documents présents",
        "documents presents",
        "quels documents",
        "liste des documents",
    )

    asks_inventory = any(term in q_lower for term in inventory_terms)

    inventory_rows = []
    inventory_sources = {}

    if asks_inventory:
        inventory_query = """
            SELECT filename, language, publication_year,
                   total_pages, document_type
            FROM documents
            ORDER BY filename
            LIMIT 20
        """

        inventory_raw = search_medical_database.invoke(
            {"sql_query": inventory_query}
        )

        try:
            inventory_data = (
                json.loads(inventory_raw)
                if isinstance(inventory_raw, str)
                else inventory_raw
            )
        except (TypeError, json.JSONDecodeError):
            inventory_data = {"success": False, "results": []}

        if inventory_data.get("success"):
            inventory_rows = inventory_data.get("results", [])

        inventory_lines = [
            "\n\nDOCUMENTS PRESENTS DANS LA BASE SQL :"
        ]

        for index, doc in enumerate(inventory_rows, start=1):
            citation_id = f"SQL{len(sql_data.get('results', [])) + index}"

            inventory_lines.append(
                "- {filename} (langue : {language}, année : {year}, "
                "pages : {pages}) [{citation}]".format(
                    filename=doc.get("filename", "Nom inconnu"),
                    language=doc.get("language") or "non précisée",
                    year=doc.get("publication_year") or "non précisée",
                    pages=doc.get("total_pages") or "non précisé",
                    citation=citation_id,
                )
            )

            inventory_sources[citation_id] = {
                "source": doc.get("filename", "Inventaire des documents"),
                "page": None,
                "language": doc.get("language") or "Inconnue",
                "kind": "sql",
            }

        sql_context += "\n".join(inventory_lines)

    # ========================================================
    # 2. RECHERCHE DOCUMENTAIRE
    # ========================================================

    document_question = question.strip()

    print("\n===== HYBRID DOCUMENT SEARCH =====")

    document_raw = search_medical_documents.invoke({
        "question": document_question
    })
    document_raw = _augment_substance_retrieval(document_question, document_raw)

    document_prepared = build_context(_tool_result_to_text(document_raw))

    document_context = document_prepared.get("context", "")
    document_sources = document_prepared.get("sources", {})

    # ========================================================
    # 3. SELECTION DYNAMIQUE ET RECHERCHE WEB (SI NECESSAIRE)
    # ========================================================
    source_decision = select_sources_for_question(question)
    web_context = ""
    web_sources = {}
    if source_decision.get("web"):
        print("\n===== WEB SEARCH SELECTIONNE PAR LE ROUTEUR LLM =====")
        web_raw = search_medical_web.invoke({"query": source_decision["query"]})
        web_prepared = build_web_context(web_raw)
        web_context = web_prepared.get("context", "")
        web_sources = web_prepared.get("sources", {})
        if not web_prepared.get("success"):
            print("Recherche Web non disponible :", web_context)
    else:
        print("\n===== WEB SEARCH NON NECESSAIRE POUR CETTE QUESTION =====")

    # ========================================================
    # 4. INSTRUCTIONS DE GENERATION
    # ========================================================

    hybrid_instruction = SystemMessage(
        content=(
            "Tu es NeuroMind AI, un assistant documentaire médical "
            "spécialisé dans Alzheimer et les troubles de la mémoire. "

            "LANGUE OBLIGATOIRE : réponds dans la même langue que la question actuelle. "
            "Si la question est en anglais, toute la réponse doit être en anglais. "
            "Si la question est en français, toute la réponse doit être en français. "
            "Réponds uniquement à la question actuelle, sans reprendre les réponses précédentes. "
            "FIDELITE TERMINOLOGIQUE : traduis précisément les expressions médicales. "
            "Par exemple, social isolation = isolement social, cognitive inactivity = inactivité cognitive, "
            "low educational attainment = faible niveau d'instruction, mid-life depression = dépression à l'âge moyen. "
            "Ne transforme jamais une expression anglaise en une notion différente ou approximative. "
            "Priorise les passages PDF directement pertinents ; ignore les résultats hors sujet. "
            "Pour une question courte, donne une réponse courte (2 à 4 phrases), sans sections inutiles. "

            "Réponds à la question en utilisant les faits SQL et les passages PDF pertinents. "
            "Utilise les données SQL et les PDF uniquement lorsqu’ils répondent directement à la question. "
            "Ne prétends pas qu'une source confirme une affirmation si son contenu ne la soutient pas. "
            "N'affiche jamais les identifiants techniques internes de la base (fact_id, IDs numériques, clés primaires). "
            "Utilise uniquement les citations [SQL1], [SQL2], [D1], [D2] et [W1], [W2] réellement fournies. "
            "Ne recopie jamais les noms de champs SQL dans la réponse finale. "

            # FIDELITE AUX DOCUMENTS
            "REGLES DE FIDELITE : "
            "Ne complète jamais les informations avec tes connaissances "
            "générales. "
            "Ne déduis jamais une information qui n'est pas soutenue "
            "par les passages. "
            "Si les documents ne permettent pas de répondre à un point, "
            "indique clairement que l'information n'est pas disponible. "

            # Les règles spécialisées sur les risques ne s'appliquent qu'aux
            # questions qui portent réellement sur les risques ou la prévention.
            + (
                "CLASSIFICATION MEDICALE STRICTE : distingue les facteurs de risque "
                "modifiables, les facteurs protecteurs et les facteurs non modifiables. "
                "Ne classe jamais un facteur protecteur comme facteur de risque. "
                "Ne déduis pas une catégorie du simple voisinage de mots. "
                "Sépare les recommandations des facteurs et ne présente que celles "
                "explicitement présentes dans les documents. "
                if is_risk_question else
                "Réponds directement à la question posée. Pour une question de définition, "
                "donne une définition concise de la maladie et ses caractéristiques "
                "directement soutenues par les passages. Ignore les faits SQL ou PDF "
                "qui ne répondent pas à cette question. N'ajoute pas de section sur les "
                "risques, la réhabilitation ou les biomarqueurs si la question ne les demande pas. "
            ) +

            # CITATIONS
            "CITATIONS : "
            "Chaque affirmation issue de la base doit citer [SQL1], [SQL2], etc. "
            "Chaque affirmation médicale doit être suivie immédiatement "
            "d'au moins une citation exacte, par exemple [D1] ou [D2]. "
            "Exemple obligatoire de forme : 'Alzheimer is the most common form of dementia [D2].' "
            "N'attends pas la fin du paragraphe pour ajouter les références. "
            "Pour une définition, utilise les passages qui définissent directement "
            "la maladie ; ne développe pas des sections sans rapport avec la question. "
            "Une réponse courte à une question courte est préférable. "
            "Une citation doit soutenir directement l'affirmation. "
            "Ajoute uniquement la citation la plus directement pertinente, au maximum deux citations par phrase. "
            "Ne cite jamais toutes les sources disponibles pour une seule affirmation. "
            "N'invente aucune source, page ou citation. "

            # FORMAT
            "FORMAT DE REPONSE : "
            "Utilise un format simple. N’ajoute des titres et des listes que si la question le nécessite. "
            "Distingue les facteurs de risque, les facteurs protecteurs, "
            "les facteurs non modifiables et les recommandations. "
            "Évite les répétitions. "
            "Ne donne pas de conseil médical personnalisé. "
            "Rappelle que les documents ne remplacent pas un avis médical. "

            "N'invente pas de recommandation si aucune recommandation n'est citée dans les sources.\n\n"
            "FAITS STRUCTURES DE LA BASE SQL :\n\n"
            + sql_context
            + "\n\nPASSAGES DOCUMENTAIRES DES PDF :\n\n"
            + (document_context or "Aucun passage documentaire pertinent n'a été retrouvé.")
            + "\n\nRESULTATS DE RECHERCHE WEB :\n\n"
            + (web_context or "Aucune recherche Web nécessaire ou disponible.")
            + (
                "\\n\\nIMPORTANT : la question exige une information actuelle, "
                "mais aucune source Web exploitable n'a été récupérée. "
                "Ne présente pas les anciens documents locaux comme les dernières "
                "recommandations en vigueur ; indique clairement cette limite."
                if source_decision.get("web") and not web_sources
                else ""
            )
        )
    )

    # ========================================================
    # 4. COMBINAISON DES SOURCES
    # ========================================================

    combined_sources = {}
    combined_sources.update(sql_prepared.get("sources", {}))
    combined_sources.update(inventory_sources)
    combined_sources.update(document_sources)
    combined_sources.update(web_sources)

    sql_fact_rows = (
        sql_data.get("results", [])
        if sql_data.get("success")
        else []
    )

    # Priorité à une réponse déterministe pour les questions explicites
    # sur les facteurs protecteurs : évite que le LLM nie les faits SQL.
    deterministic_answer = _build_protective_factors_answer(
        question=question,
        sql_rows=sql_fact_rows,
    )

    if not deterministic_answer:
        deterministic_answer = _build_cross_source_risk_answer(
            question=question,
            sql_rows=sql_fact_rows,
            document_context=document_context,
        )

    if not deterministic_answer:
        deterministic_answer = _build_who_recommendations_answer(
            question=question,
            document_context=document_context,
            document_sources=document_sources,
            sql_rows=sql_fact_rows,
        )

    if not deterministic_answer:
        deterministic_answer = _build_inventory_prevention_answer(
            question=question,
            inventory_rows=inventory_rows,
            fact_rows=(
                sql_data.get("results", [])
                if sql_data.get("success")
                else []
            ),
        )

    print("\n===== HYBRID CONTEXT BUILDER =====")
    print("Lignes SQL :", sql_prepared.get("row_count", 0))
    print("Sources SQL :", len(sql_prepared.get("sources", {})))
    print("Sources PDF :", len(document_sources))
    print("Sources Web :", len(web_sources))
    print("Total sources citables :", len(combined_sources))

    return {
        "messages": [hybrid_instruction],
        "context": (
            "FAITS SQL :\n" + sql_context
            + "\n\nPASSAGES PDF :\n" + document_context
            + "\n\nRESULTATS WEB :\n" + web_context
        ),
        "sources": combined_sources,
        "hybrid_done": True,
        "hybrid_sql_answer": sql_answer,
        "hybrid_has_document_sources": bool(document_sources),
        "hybrid_has_sql_sources": bool(sql_prepared.get("sources", {})),
        "deterministic_answer": deterministic_answer or "",
        "tool_rounds": state.get("tool_rounds", 0) + 2
    }


def route_initial(state: AgentState):
    question = ""
    for message in reversed(state["messages"]):
        if isinstance(message, HumanMessage):
            question = str(message.content)
            break

    route = detect_tool_route(question)
    if route == "both":
        print("\n===== ROUTAGE INITIAL : SQL + DOCUMENTS =====")
        return "hybrid"
    if route == "sql":
        print("\\n===== ROUTAGE INITIAL : SQL DIRECT =====")
        return "direct_sql"
    if route == "documents":
        print("\\n===== ROUTAGE INITIAL : DOCUMENTS UNIQUEMENT =====")
        return "direct_documents"
    # Par défaut, NeuroMind AI consulte les deux sources médicales.
    # Cela évite qu'une question courte reçoive une réponse issue uniquement
    # des connaissances internes du LLM.
    print("\n===== ROUTAGE INITIAL : SQL + DOCUMENTS PAR DEFAUT =====")
    return "hybrid"


def assistant(state: AgentState):
    """
    Assistant LangGraph :
    - utilise les outils pour récupérer les données ;
    - génère la réponse après récupération des passages ;
    - applique des règles strictes de classification médicale.
    """

    # ========================================================
    # 1. REPONSE SQL DIRECTE
    # ========================================================

    if state.get("direct_sql_done", False):
        answer = state.get("direct_sql_answer", "")
        return {
            "messages": [AIMessage(content=answer)]
        }

    # Réponse déterministe pour les questions de facteurs de risque couvertes
    # explicitement par les passages PDF récupérés.
    if state.get("deterministic_answer") and not state.get("hybrid_done", False):
        return {"messages": [AIMessage(content=state["deterministic_answer"])]}

    # ========================================================
    # 2. CHEMIN HYBRIDE SQL + DOCUMENTS
    # ========================================================

    # ========================================================
    # 2. CHEMIN HYBRIDE SQL + DOCUMENTS
    # ========================================================

    if state.get("hybrid_done", False):
        deterministic_answer = state.get("deterministic_answer", "")
        if deterministic_answer:
            print("\n===== REPONSE STRUCTUREE AVEC CITATIONS SQL DETERMINISTES =====")
            return {"messages": [AIMessage(content=deterministic_answer)]}

        hybrid_prompt = None
        current_question = ""

        for message in reversed(state["messages"]):
            if isinstance(message, HumanMessage) and not current_question:
                current_question = str(message.content)

            if (
                isinstance(message, SystemMessage)
                and "FAITS STRUCTURES DE LA BASE SQL" in str(message.content)
                and hybrid_prompt is None
            ):
                hybrid_prompt = message

            if current_question and hybrid_prompt is not None:
                break

        if hybrid_prompt is None or not current_question:
            return {
                "messages": [AIMessage(
                    content="Je ne peux pas produire une réponse fiable : "
                            "le contexte de recherche ou la question est manquant."
                )]
            }

        # Identifiants réellement disponibles dans les sources
        sources = state.get("sources", {})
        allowed_ids = list(sources.keys())

        if not allowed_ids:
            return {
                "messages": [AIMessage(
                    content="Aucune source vérifiable n'a été retrouvée."
                )]
            }

        allowed_citations = ", ".join(
            f"[{source_id}]" for source_id in allowed_ids
        )

        # Message utilisateur enrichi avec des consignes explicites
        generation_request = HumanMessage(
            content=(
                f"QUESTION :\n{current_question}\n\n"

                "CONSIGNES OBLIGATOIRES POUR LA REPONSE :\n"
                "1. Réponds directement à la question en français ou en anglais "
                "selon la langue demandée.\n"
                "2. Utilise exclusivement les informations du contexte fourni "
                "dans le message système.\n"
                "3. Chaque affirmation factuelle doit être suivie immédiatement "
                "d'une citation exacte entre crochets.\n"
                "4. Pour chaque élément d'une liste, ajoute sa propre citation.\n"
                "5. N'invente aucune date, recommandation ou source.\n"
                "6. Si une information n'est pas présente dans les sources, "
                "signale-le clairement.\n"
                "7. Ne mélange jamais facteurs de risque et facteurs protecteurs.\n\n"
                "8. Ne crée pas de paragraphe contenant plusieurs affirmations "
                "sans citations.\n"
                "9. Chaque phrase factuelle doit contenir une citation valide.\n"
                "10. Utilise les sources PDF [D1], [D2], etc. pour les informations "
                "issues des documents, les sources SQL pour les données de la base "
                "et les sources Web [W1], [W2], etc. pour les informations du Web.\n"
                "11. N'utilise jamais une citation SQL pour justifier une information "
                "qui provient uniquement d'un document PDF.\n"
                "12. Ne produis aucun commentaire sur les citations ou la validation.\n"

                f"IDENTIFIANTS DE CITATION AUTORISES :\n{allowed_citations}\n\n"

                "FORMAT ATTENDU :\n"
                "Une courte introduction avec citation.\n"
                "Puis des points numérotés, chacun accompagné d'une citation.\n"
                "Aucune affirmation factuelle sans citation.\n"
                "Retourne uniquement la réponse finale."
            )
        )

        print("\n===== GENERATION HYBRIDE AVEC CITATIONS EXPLICITES =====")
        print("Sources disponibles :", allowed_ids)

        response = llm.invoke([
            hybrid_prompt,
            generation_request
        ])

        answer = str(response.content).strip()

        print("\n===== REPONSE BRUTE DU LLM =====")
        print(answer)

        return {
            "messages": [AIMessage(content=answer)]
        }

    # ========================================================
    # 3. APRES RECUPERATION D'UN PASSAGE DOCUMENTAIRE
    # ========================================================

    last_message = state["messages"][-1]

    if (
        isinstance(last_message, ToolMessage)
        and last_message.name == "search_medical_documents"
    ):

        medical_rules = SystemMessage(
            content=(
                "INSTRUCTIONS PRIORITAIRES POUR L'ANALYSE MEDICALE : "

                "Analyse attentivement les passages PDF fournis "
                "par le Document Tool avant de rédiger la réponse. "

                "Pour toute question sur les facteurs de risque "
                "de démence, examine chaque facteur individuellement. "

                "DISTINGUE STRICTEMENT : "

                "A. FACTEURS DE RISQUE MODIFIABLES : "
                "Un élément ne peut être placé ici que si les passages "
                "indiquent qu'il augmente le risque et qu'il est modifiable. "

                "B. FACTEURS PROTECTEURS : "
                "Présente séparément les éléments associés à une diminution "
                "du risque. "

                "C. FACTEURS NON MODIFIABLES : "
                "Présente séparément les facteurs qui ne peuvent pas "
                "être modifiés directement. "

                "INTERDICTIONS : "
                "Ne classe jamais des éléments ensemble simplement "
                "parce qu'ils apparaissent dans le même paragraphe. "

                "Ne présente pas un niveau d'éducation élevé, "
                "une alimentation méditerranéenne ou une activité "
                "cognitive régulière comme des facteurs de risque "
                "lorsque les documents les décrivent comme protecteurs. "

                "Ne présente jamais les facteurs génétiques comme "
                "des facteurs modifiables. "

                "Ne déduis pas le rôle d'un facteur à partir de son "
                "simple voisinage avec d'autres éléments. "

                "Si les passages ne permettent pas de déterminer "
                "la catégorie d'un facteur, indique explicitement "
                "que sa classification n'est pas établie par les documents. "

                "RECOMMANDATIONS : "
                "Présente-les dans une section distincte. "
                "Ne transforme pas les objectifs de politique publique "
                "en conseils médicaux individuels. "

                "CITATIONS : "
                "Utilise uniquement les identifiants [D1], [D2], etc. "
                "présents dans les passages récupérés. "
                "Chaque affirmation médicale doit avoir une citation "
                "qui soutient directement cette affirmation. "
                "N'invente aucune source ni aucun numéro de page. "

                "FIDELITE : "
                "Utilise uniquement les informations des passages PDF. "
                "Si les preuves sont insuffisantes, dis-le clairement. "
                "Réponds dans la langue de l'utilisateur. "
                "Réponds en 5 à 10 puces maximum. "
                "Ne répète jamais un même facteur. "
                "Chaque puce doit contenir une seule idée et sa citation [D#]. "
                "N'ajoute pas de titre sans nécessité. "
                "Ne remplaces pas un professionnel de santé."
            )
        )

        response = llm.invoke(
            [
                medical_rules,
                *state["messages"]
            ]
        )

        return {
            "messages": [response]
        }

    # ========================================================
    # 4. APPEL NORMAL DU LLM AVEC LES OUTILS
    # ========================================================

    response = llm_with_tools.invoke(state["messages"])

    updates = {
        "messages": [response]
    }

    if getattr(response, "tool_calls", None):
        updates["tool_rounds"] = state.get("tool_rounds", 0) + 1

    return updates


def tool_limit_fallback(state: AgentState):
    """Force une réponse sans nouvel appel d'outil après la limite."""
    fallback_prompt = SystemMessage(
        content=(
            "La limite de recherches a été atteinte. "
            "Réponds maintenant avec les informations déjà présentes "
            "dans la conversation et le contexte. "
            "N'appelle aucun outil. Si les informations sont insuffisantes, "
            "dis-le clairement. Respecte les citations [D1], [D2], "
            "[SQL1], etc. déjà fournies. N'invente aucune source."
        )
    )
    response = llm.invoke([fallback_prompt] + state["messages"])
    return {"messages": [response]}


# ============================================================
# 5. PREPARATION DES RESULTATS DES OUTILS
# ============================================================

def prepare_document_context(state: AgentState):
    last_message = state["messages"][-1]
    if not isinstance(last_message, ToolMessage):
        raise ValueError("Le dernier message doit être un ToolMessage.")

    prepared = build_context(last_message.content)

    updated_tool_message = ToolMessage(
        content=prepared["context"],
        tool_call_id=last_message.tool_call_id,
        name=last_message.name,
        id=last_message.id,
    )

    print("\n===== DOCUMENT CONTEXT BUILDER =====")
    print("Nombre de sources :", len(prepared["sources"]))

    return {
        "messages": [updated_tool_message],
        "context": prepared["context"],
        "sources": prepared["sources"],
    }


def prepare_sql_context(state: AgentState):
    last_message = state["messages"][-1]
    if not isinstance(last_message, ToolMessage):
        raise ValueError("Le dernier message doit être un ToolMessage.")

    prepared = build_sql_context(last_message.content)

    updated_tool_message = ToolMessage(
        content=prepared["context"],
        tool_call_id=last_message.tool_call_id,
        name=last_message.name,
        id=last_message.id,
    )

    print("\n===== SQL CONTEXT BUILDER =====")
    print("Nombre de lignes :", prepared.get("row_count", 0))
    print("Sources documentaires :", len(prepared["sources"]))

    return {
        "messages": [updated_tool_message],
        "context": prepared["context"],
        "sources": prepared["sources"],
    }


# ============================================================
# 6. ROUTAGE APRES EXECUTION DES TOOLS
# ============================================================

def route_after_tools(state: AgentState):
    last_message = state["messages"][-1]

    if not isinstance(last_message, ToolMessage):
        raise ValueError("Le dernier message doit être un ToolMessage.")

    if last_message.name == "search_medical_documents":
        return "document_context"

    if last_message.name == "search_medical_database":
        return "sql_context"

    raise ValueError(f"Outil non reconnu : {last_message.name}")


# ============================================================
# 7. VALIDATION DES CITATIONS (SANS FORMATAGE)
# ============================================================

def validate_citations_node(state: AgentState):
    """Valide les citations et sépare les preuves SQL des preuves PDF."""
    last_message = state["messages"][-1]
    answer = str(last_message.content or "")
    sources = state.get("sources", {})

    validation = _validate_response(answer, sources)

    if state.get("hybrid_done", False):
        validation["hybrid_category_errors"] = []
        if sources and not re.search(r"\[(?:D|SQL|W)\d+\]", answer):
            validation["is_valid"] = False
            validation["hybrid_category_errors"].append(
                "aucune citation documentaire ou SQL dans la réponse"
            )

    if not sources:
        validation["is_valid"] = False
        validation["no_citable_sources"] = True

    print("\n===== CITATION VALIDATOR =====")
    print("Citations valides :", validation["valid_ids"])
    print("Citations invalides :", validation["invalid_ids"])
    print("Lignes sans citation :", len(validation["uncited_lines"]))

    print("DETAIL DES LIGNES SANS CITATION :")
    for line in validation["uncited_lines"]:
        print("  ->", repr(line))

    print("Sources citables :", len(sources))
    print("Erreurs de catégories :", validation.get("hybrid_category_errors", []))
    print("Réponse valide :", validation["is_valid"])

    return {"citation_validation": validation}


# ============================================================
# 8. NODE : REFLECTION
# ============================================================

def reflection(state: AgentState):
    context = state.get("context", "")
    sources = state.get("sources", {})
    attempts = state.get("reflection_attempts", 0)

    question = ""
    for message in reversed(state["messages"]):
        if isinstance(message, HumanMessage):
            question = message.content
            break

    previous_answer = state["messages"][-1].content
    allowed_ids = list(sources.keys())

    if sources:
        allowed_examples = ", ".join(f"[{item}]" for item in allowed_ids)
        citation_rule = (
            "La réponse précédente a échoué à la validation des citations. "
            "Réécris-la. CHAQUE ligne contenant une information médicale "
            "ou factuelle issue du contexte doit contenir au moins une "
            "citation exacte entre crochets, placée immédiatement à la fin "
            "de l'affirmation concernée. Réponds de façon concise et directement "
            "à la question, sans ajouter de sections hors sujet. "
            f"Identifiants autorisés : {allowed_examples}. "
            f"Exemples de citations autorisées : {allowed_examples}. "
            "N'utilise aucun identifiant absent de cette liste. "
            "Ne laisse aucune affirmation factuelle sans citation. "
            "Supprime toute phrase de conclusion générale qui ne peut pas "
            "être directement justifiée par une source précise. "
            "Ne termine pas par une reformulation non sourcée des facteurs. "
            "Chaque élément d'une liste doit avoir sa propre citation. "
            "Si une phrase n'est pas directement soutenue par les sources, "
            "supprime-la au lieu d'essayer de la justifier artificiellement."
            "Ne donne aucun commentaire sur ton travail de correction. "
            "Ne dis jamais que tu as corrigé, vérifié ou respecté les citations. "
            "Retourne uniquement la réponse médicale destinée à l'utilisateur. "
            "Chaque paragraphe contenant une information factuelle doit comporter "
            "au moins une citation valide. Les titres seuls (ex. **Facteurs de risque**) "
            "ne nécessitent pas de citation ; les puces factuelles, oui. "
        )
    else:
        citation_rule = (
            "Aucune source documentaire citable n'est disponible. "
            "N'invente aucune citation. Utilise uniquement les résultats "
            "SQL effectivement fournis et précise leurs limites."
        )

    reflection_prompt = SystemMessage(
        content=(
            "Tu es le module Reflection de NeuroMind AI. "
            "Réécris la réponse en utilisant exclusivement les informations "
            "du contexte fourni. Réponds dans la langue de la question. "
            "Conserve impérativement la classification médicale : un facteur protecteur "
            "ne doit jamais être placé parmi les facteurs de risque. "
            "Sépare facteurs de risque modifiables, facteurs protecteurs et recommandations. "
            "Ne déduis pas une catégorie du simple voisinage de mots dans une phrase. "
            "N'affiche jamais les identifiants techniques internes (fact_id, IDs numériques, clés primaires). "
            "Utilise uniquement les identifiants exacts présents dans la liste autorisée. "
            "Écris chaque citation exclusivement entre crochets. "
            "Les formats autorisés sont [D1], [SQL1] et [W1], "
            "mais utilise uniquement les identifiants réellement présents dans la liste autorisée. "
            "N'ajoute aucun numéro de page : il sera fourni depuis les métadonnées. "
            "N'invente aucun fait, aucune source, aucune page ni citation. "
            f"{citation_rule} "
            "Retourne uniquement la réponse corrigée, sans commentaire "
            "sur le processus de correction."
        )
    )

    reflection_input = HumanMessage(
        content=(
            f"QUESTION :\n{question}\n\n"
            f"CONTEXTE RETOURNÉ PAR LES OUTILS :\n{context}\n\n"
            f"RÉPONSE À CORRIGER :\n{previous_answer}\n\n"
            "Réécris maintenant la réponse en respectant strictement "
            "les règles de citation."
        )
    )

    print("\n===== REFLECTION =====")
    print("Tentative de correction :", attempts + 1)
    print("Identifiants autorisés :", allowed_ids)

    response = llm.invoke([reflection_prompt, reflection_input])

    return {
        "messages": [response],
        "reflection_attempts": attempts + 1,
    }


# ============================================================
# 9. FINALISATION DE LA REPONSE
# ============================================================

def finalize_answer(state: AgentState):
    """Valide le texte final avant conversion des citations en références lisibles."""
    last_message = state["messages"][-1]
    answer = str(last_message.content or "")
    sources = state.get("sources", {})

    # format_sources nettoie d'abord les identifiants inconnus, puis valide
    # le texte nettoyé. La validation ne doit pas être celle d'avant Reflection.
    formatted_answer, _ = format_sources(answer, sources)
    final_validation = _validate_response(answer, sources)

    print("\n===== VALIDATION FINALE APRES NETTOYAGE =====")
    print("Citations valides :", final_validation.get("valid_ids", []))
    print("Citations invalides restantes :", final_validation.get("invalid_ids", []))
    print("Lignes sans citation :", len(final_validation.get("uncited_lines", [])))
    print("Réponse finale valide :", final_validation.get("is_valid", False))

    if sources and not final_validation.get("is_valid", False):
        # Ne jamais afficher une réponse médicale dont les affirmations ne
        # satisfont pas la validation formelle. Pas de citations fabriquées.
        formatted_answer = (
            "Je ne peux pas fournir une réponse suffisamment vérifiable à partir "
            "des résultats récupérés. Reformulez la question ou relancez la recherche "
            "avec des sources plus directement pertinentes."
        )
    elif not sources:
        formatted_answer = (
            "Aucune source exploitable n'a été retrouvée dans la base documentaire. "
            "Je préfère ne pas produire d'affirmation médicale non vérifiée."
        )

    updated_message = last_message.model_copy(update={"content": formatted_answer})
    print("\n===== FINAL ANSWER =====")
    print("Finalisation terminée.")
    return {"messages": [updated_message], "citation_validation": final_validation}


# ============================================================
# 10. ROUTAGES
# ============================================================

def route_after_assistant(state: AgentState):
    last_message = state["messages"][-1]

    if getattr(last_message, "tool_calls", None):
        if state.get("tool_rounds", 0) >= MAX_TOOL_ROUNDS:
            print("\nLimite d'appels des outils atteinte.")
            return "tool_limit"
        return "tools"

    return "validate"


def route_after_validation(state: AgentState):
    validation = state.get("citation_validation", {})
    attempts = state.get("reflection_attempts", 0)

    if validation.get("is_valid", False):
        print("\nValidation réussie.")
        return "finalize"

    if attempts < MAX_REFLECTION_ATTEMPTS:
        print("\nValidation non réussie. Une correction Reflection sera tentée.")
        return "reflection"

    print("\nNombre maximal de corrections atteint.")
    return "finalize"


# ============================================================
# 11. CONSTRUCTION DU GRAPHE LANGGRAPH
# ============================================================

builder = StateGraph(AgentState)

builder.add_node("assistant", assistant)
builder.add_node("direct_sql", direct_sql_node)
builder.add_node("direct_documents", direct_document_node)
builder.add_node("hybrid", hybrid_retrieval_node)
builder.add_node("tools", ToolNode(tools))
builder.add_node("tool_limit", tool_limit_fallback)
builder.add_node("document_context", prepare_document_context)
builder.add_node("sql_context", prepare_sql_context)
builder.add_node("validate", validate_citations_node)
builder.add_node("reflection", reflection)
builder.add_node("finalize", finalize_answer)

builder.add_conditional_edges(
    START,
    route_initial,
    {
        "direct_sql": "direct_sql",
        "direct_documents": "direct_documents",
        "hybrid": "hybrid",
        "assistant": "assistant",
    },
)

builder.add_edge("direct_sql", "sql_context")
builder.add_edge("direct_documents", "assistant")
builder.add_edge("hybrid", "assistant")

builder.add_conditional_edges(
    "assistant",
    route_after_assistant,
    {
        "tools": "tools",
        "tool_limit": "tool_limit",
        "validate": "validate",
    },
)

builder.add_conditional_edges(
    "tools",
    route_after_tools,
    {
        "document_context": "document_context",
        "sql_context": "sql_context",
    },
)

builder.add_edge("document_context", "assistant")
builder.add_edge("sql_context", "assistant")
builder.add_edge("tool_limit", "validate")

builder.add_conditional_edges(
    "validate",
    route_after_validation,
    {
        "reflection": "reflection",
        "finalize": "finalize",
    },
)

builder.add_edge("reflection", "validate")
builder.add_edge("finalize", END)

agent_graph = builder.compile()


# ============================================================
# 12. FONCTION PRINCIPALE
# ============================================================


def ask_agent(question: str):
    """Lance NeuroMind AI avec des limites explicites de boucles."""

    system_message = SystemMessage(
        content=(
            "Tu es NeuroMind AI, un assistant documentaire spécialisé "
            "dans Alzheimer et les troubles de la mémoire. "

            "Tu disposes de trois outils : "
            "1) search_medical_documents pour rechercher des passages dans les PDF ; "
            "2) search_medical_database pour interroger la base SQLite avec des requêtes SELECT en lecture seule ; "
            "3) search_medical_web pour rechercher des informations médicales externes et récentes. "
            "N'utilise le Web que si la question demande une actualisation, une information récente, "
            "ou si les sources locales sont insuffisantes. Pour une question couverte par les PDF et SQL, "
            "privilégie ces sources locales. "

            # SELECTION DES OUTILS
            "REGLES DE SELECTION DES OUTILS : "
            "Utilise search_medical_database pour les comptages, "
            "statistiques, classements, filtres et agrégations SQL. "

            "Utilise search_medical_documents pour les symptômes, "
            "facteurs de risque, recommandations, mécanismes et "
            "informations médicales qualitatives présentes dans les PDF. "

            "Utilise les deux outils uniquement si la question exige "
            "à la fois des données SQL et des explications documentaires. "

            # CITATIONS
            "REGLES DE CITATION : "
            "Après une recherche documentaire, utilise les identifiants "
            "[D1], [D2], etc. réellement fournis par le contexte. "

            "Après une recherche SQL avec provenance, utilise "
            "[SQL1], [SQL2], etc. "

            "Chaque affirmation factuelle doit être accompagnée d'une citation au format exact [D1], [SQL1] ou [W1]. "
            "N'écris jamais les citations sous la forme (D1, page 27) et n'ajoute jamais toi-même un numéro de page. "
            "Les pages seront affichées automatiquement à partir des métadonnées des sources. "
            "N'invente aucune source, page ou citation. "

            # CLASSIFICATION MEDICALE
            "CLASSIFICATION MEDICALE OBLIGATOIRE : "

            "Analyse chaque facteur individuellement à partir "
            "des passages documentaires. "

            "1. FACTEURS DE RISQUE MODIFIABLES : "
            "Présente uniquement les éléments qui augmentent le risque "
            "et qui peuvent être modifiés. "

            "2. FACTEURS PROTECTEURS : "
            "Présente séparément les éléments associés à une diminution "
            "du risque ou à une meilleure protection cognitive. "

            "3. FACTEURS NON MODIFIABLES : "
            "Présente séparément les facteurs qui ne peuvent pas être "
            "modifiés directement. "

            "REGLE ABSOLUE : "
            "Ne classe jamais plusieurs éléments dans une même catégorie "
            "simplement parce qu'ils apparaissent dans la même phrase "
            "ou le même paragraphe. "

            "Le niveau d'éducation élevé, l'alimentation méditerranéenne "
            "et les activités cognitives régulières ne doivent pas être "
            "présentés comme des facteurs de risque lorsqu'ils sont "
            "décrits comme protecteurs. "

            "Ne présente jamais les facteurs génétiques comme modifiables. "

            "Si le rôle d'un facteur n'est pas clairement établi "
            "dans les passages, indique : "
            "'Classification non déterminée par les documents.' "

            "N'invente aucune classification médicale. "
            "Ne complète pas les documents avec des connaissances "
            "non présentes dans les passages récupérés. "

            # RECOMMANDATIONS
            "RECOMMANDATIONS : "
            "Présente les recommandations de prévention dans une section "
            "distincte des facteurs de risque. "
            "Utilise uniquement les recommandations réellement mentionnées "
            "dans les documents. "

            # PRESENTATION
            "FORMAT DE REPONSE : "
            "Utilise un format simple. N’ajoute des titres et des listes que si la question le nécessite. "
            "Évite les répétitions. "
            "Réponds dans la langue de l'utilisateur. "
            "Tu ne remplaces pas un professionnel de santé."
        )
    )

    result = agent_graph.invoke(
        {
            "messages": [
                system_message,
                HumanMessage(content=question),
            ],
            "context": "",
            "sources": {},
            "citation_validation": {},
            "reflection_attempts": 0,
            "tool_rounds": 0,
            "direct_sql_done": False,
            "hybrid_done": False,
            "hybrid_sql_answer": "",
            "hybrid_has_document_sources": False,
            "hybrid_has_sql_sources": False,
            "deterministic_answer": "",
        },
        config={"recursion_limit": 30},
    )

    return result["messages"][-1].content

def _build_who_recommendations_answer(
    question: str,
    document_context: str,
    document_sources: dict,
    sql_rows: list = None,
):
    """Construit une réponse OMS 2026 sans répéter les recommandations."""

    q = (question or "").lower()

    if not any(term in q for term in (
        "oms", "who", "organisation mondiale de la santé"
    )):
        return None

    passages = _extract_pdf_passages(document_context)

    if not passages:
        return None

    recommendations = {}

    asks_cognitive = any(term in q for term in (
        "stimulation cognitive", "cognitive stimulation",
        "entraînement cognitif", "entrainement cognitif",
        "cognitive training", "interventions sociales",
        "social activity",
    ))

    asks_physical = any(term in q for term in (
        "activité physique", "activite physique",
        "physical activity", "exercice physique",
    ))

    asks_substances = any(term in q for term in (
        "tabac", "tabagisme", "tobacco", "smoking",
        "alcool", "alcohol", "consommation d'alcool",
    ))

    asks_metabolic = any(term in q for term in (
        "diabète", "diabete", "diabetes",
        "hypertension", "tension artérielle",
        "tension arterielle", "blood pressure",
    ))

    asks_air_pollution = any(term in q for term in (
        "pollution atmosphérique", "pollution atmospherique",
        "pollution de l'air", "pollution de l’air",
        "pollution de l'air ambiant", "pollution domestique",
        "air pollution", "ambient air", "household air",
        "pm2.5", "pm10",
    ))

    for cid, raw_content in passages.items():

        # Normalisation des espaces et des retours à la ligne.
        content = " ".join(
            (raw_content or "").lower().split()
        )

        # ====================================================
        # 1. STIMULATION ET ENTRAÎNEMENT COGNITIFS
        # ====================================================

        if asks_cognitive:

            if "engagement in cognitive stimulation" in content:
                recommendations.setdefault(
                    "stimulation",
                    "- **Stimulation cognitive :** elle peut être encouragée "
                    "(recommandation conditionnelle, niveau de preuve très faible). "
                    f"[{cid}]"
                )

            if (
                "cognitive training" in content
                and "may be offered to older" in content
                and (
                    "normal cognition" in content
                    or "mild cognitive impairment" in content
                )
            ):
                recommendations.setdefault(
                    "training",
                    "- **Entraînement cognitif :** il peut être proposé aux "
                    "personnes âgées ayant une cognition normale ou un trouble "
                    "cognitif léger (recommandation conditionnelle, niveau de "
                    f"preuve faible). [{cid}]"
                )

            if (
                "social activity interventions" in content
                and "may be recommended to adults" in content
                and "certainty of evidence: very low" in content
            ):
                recommendations.setdefault(
                    "social",
                    "- **Interventions sociales :** elles peuvent être "
                    "recommandées aux adultes ayant une cognition normale ou "
                    "un trouble cognitif léger (recommandation conditionnelle, "
                    f"niveau de preuve très faible). [{cid}]"
                )

        # ====================================================
        # 2. TABAC ET ALCOOL
        # ====================================================

        if asks_substances:

            if (
                "interventions for tobacco cessation should be offered" in content
                and "strength of recommendation: strong" in content
                and "certainty of evidence: low" in content
            ):
                recommendations.setdefault(
                    "tobacco",
                    "- **Tabagisme :** des interventions d'aide à l'arrêt du "
                    "tabac devraient être proposées aux adultes qui consomment "
                    "du tabac (recommandation forte, niveau de preuve faible). "
                    f"[{cid}]"
                )

            alcohol_intervention_present = (
                (
                    "interventions aimed at reducing or ceasing" in content
                    or "interventions to reduce or stop" in content
                    or "interventions to reduce or cease" in content
                    or "reducing or stopping" in content
                    or "reduce or stop hazardous" in content
                )
                and (
                    "hazardous and harmful drinking" in content
                    or "hazardous or harmful drinking" in content
                    or "harmful use of alcohol" in content
                )
            )

            if (
                alcohol_intervention_present
                and "may be offered to adults" in content
                and "strength of recommendation: conditional" in content
                and "certainty of evidence: moderate" in content
            ):
                recommendations.setdefault(
                    "alcohol",
                    "- **Alcool :** des interventions visant à réduire ou "
                    "arrêter la consommation d'alcool à risque ou nocive, "
                    "avec un soutien aux personnes dépendantes, peuvent être "
                    "proposées aux adultes ayant une cognition normale ou un "
                    "trouble cognitif léger (recommandation conditionnelle, "
                    "niveau de preuve modéré). "
                    f"[{cid}]"
                )

        # ====================================================
        # 3. ACTIVITÉ PHYSIQUE
        # ====================================================

        if asks_physical:

            if (
                "physical activity should be recommended" in content
                and "normal cognition" in content
            ):
                recommendations.setdefault(
                    "physical_normal",
                    "- **Cognition normale :** l'activité physique devrait "
                    "être recommandée (recommandation forte, niveau de preuve "
                    f"modéré). [{cid}]"
                )

            if (
                "physical activity may be recommended" in content
                and "mild cognitive impairment" in content
            ):
                recommendations.setdefault(
                    "physical_mci",
                    "- **Trouble cognitif léger :** l'activité physique peut "
                    "être recommandée (recommandation conditionnelle, niveau "
                    f"de preuve faible). [{cid}]"
                )

        # ====================================================
        # 4. POLLUTION ATMOSPHÉRIQUE - Q7
        # ====================================================

        if asks_air_pollution:
            if (
                "reducing exposure to ambient air pollution" in content
                and "strength of recommendation: conditional" in content
                and "certainty of evidence: very low" in content
            ):
                recommendations.setdefault(
                    "ambient_air_pollution",
                    "- **Pollution atmosphérique ambiante :** réduire "
                    "l’exposition à la pollution de l’air extérieur, "
                    "notamment aux particules fines PM2.5, peut réduire le "
                    "risque ou l’incidence du déclin cognitif et/ou de la "
                    "démence (recommandation conditionnelle, certitude des "
                    f"preuves très faible). [{cid}]"
                )

            if (
                "reducing exposure to household air pollution" in content
                and "strength of recommendation: conditional" in content
                and "certainty of evidence: very low" in content
            ):
                recommendations.setdefault(
                    "household_air_pollution",
                    "- **Pollution de l’air domestique :** réduire "
                    "l’exposition à la pollution de l’air à l’intérieur "
                    "des habitations peut réduire le risque ou l’incidence "
                    "du déclin cognitif et/ou de la démence "
                    "(recommandation conditionnelle, certitude des preuves "
                    f"très faible). [{cid}]"
                )

        # ====================================================
        # 5. DIABÈTE ET HYPERTENSION - Q6
        # ====================================================

        # ====================================================
        # 4. POLLUTION ATMOSPHÉRIQUE ET DOMESTIQUE (Q7)
        # ====================================================

        if asks_air_pollution:

            if (
                "reducing exposure to ambient air pollution" in content
                and "strength of recommendation: conditional" in content
                and "certainty of evidence: very low" in content
            ):
                recommendations.setdefault(
                    "ambient_air_pollution",
                    "- **Pollution atmosphérique ambiante :** réduire "
                    "l’exposition à la pollution de l’air extérieur, "
                    "particulièrement aux particules fines PM2.5, peut réduire "
                    "le risque ou l’incidence du déclin cognitif et/ou de la "
                    "démence (recommandation conditionnelle, certitude des "
                    f"preuves très faible). [{cid}]"
                )

            if (
                "reducing exposure to household air pollution" in content
                and "strength of recommendation: conditional" in content
                and "certainty of evidence: very low" in content
            ):
                recommendations.setdefault(
                    "household_air_pollution",
                    "- **Pollution de l’air domestique :** réduire "
                    "l’exposition à la pollution de l’air à l’intérieur "
                    "des habitations peut réduire le risque ou l’incidence "
                    "du déclin cognitif et/ou de la démence "
                    "(recommandation conditionnelle, certitude des preuves "
                    f"très faible). [{cid}]"
                )

        # ====================================================
        # 5. DIABÈTE ET HYPERTENSION
        # ====================================================

        if asks_metabolic:

            # Gestion du diabète.
            if (
                "management of diabetes may be offered" in content
                and "adults with diabetes" in content
                and "strength of recommendation: conditional" in content
                and "certainty of evidence: very low" in content
            ):
                recommendations.setdefault(
                    "diabetes",
                    "- **Diabète :** la gestion du diabète peut être proposée "
                    "aux adultes atteints de diabète afin de réduire le risque "
                    "de déclin cognitif ou de démence "
                    "(recommandation conditionnelle, niveau de preuve très faible). "
                    f"[{cid}]"
                )

            # Gestion de l'hypertension.
            if (
                "management of hypertension may be offered" in content
                and "adults with hypertension" in content
                and "strength of recommendation: conditional" in content
                and "certainty of evidence: very low" in content
            ):
                recommendations.setdefault(
                    "hypertension",
                    "- **Hypertension :** la gestion de l'hypertension peut "
                    "être proposée aux adultes atteints d'hypertension afin "
                    "de réduire le risque de déclin cognitif ou de démence "
                    "(recommandation conditionnelle, niveau de preuve très faible). "
                    f"[{cid}]"
                )

    if not recommendations:
        return None

    return (
        "Selon les recommandations de l'OMS 2026 :\n\n"
        + "\n".join(recommendations.values())
    )
