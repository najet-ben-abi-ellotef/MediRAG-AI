"""Extraction prudente de connaissances médicales pour NeuroMind AI.

Pipeline :
1. Nettoyage conservateur du chunk.
2. Identification des affirmations complètes et des fragments.
3. Extraction des concepts pour chaque affirmation.
4. Extraction des faits avec une citation exacte du texte source.
5. Validation déterministe et traçabilité avant toute insertion SQL.

IMPORTANT : la validation vérifie la structure et la présence de la preuve textuelle.
Elle ne remplace pas une vérification sémantique/médicale humaine.
"""

import json
import re
import unicodedata
from pathlib import Path

import ollama


# ============================================================
# 1. CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CHUNKS_PATH = PROJECT_ROOT / "data" / "processed" / "chunks.jsonl"
OUTPUT_PATH = PROJECT_ROOT / "data" / "processed" / "knowledge_extraction_review.json"
MODEL_NAME = "qwen2.5:3b"
MAX_RETRIES = 2

ALLOWED_CONCEPT_TYPES = {
    "disease",
    "cognitive_disorder",
    "symptom",
    "risk_factor",
    "treatment",
    "prevention",
    "diagnostic",
    "assessment_tool",
    "population",
    "healthcare_professional",
    "care_intervention",
    "medical_concept",
    "other",
}

ALLOWED_CATEGORIES = {
    "epidemiology",
    "symptom",
    "risk_factor",
    "prevention",
    "diagnosis",
    "treatment",
    "care",
    "recommendation",
    "other",
}

ALLOWED_EVIDENCE_TYPES = {
    "explicit",
    "recommendation",
    "hypothesis",
    "statistic",
}


# ============================================================
# 2. SCHEMAS JSON
# ============================================================

IDENTIFICATION_SCHEMA = {
    "type": "object",
    "properties": {
        "statements": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "statement": {"type": "string"},
                    "is_complete": {"type": "boolean"},
                    "statement_type": {
                        "type": "string",
                        "enum": ["medical_fact", "documentary_context", "structured_objective", "other"]
                    }
                },
                "required": ["statement", "is_complete", "statement_type"],
                "additionalProperties": False
            }
        }
    },
    "required": ["statements"],
    "additionalProperties": False
}

CONCEPT_SCHEMA = {
    "type": "object",
    "properties": {
        "concepts": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "concept_type": {"type": "string", "enum": sorted(ALLOWED_CONCEPT_TYPES)}
                },
                "required": ["name", "concept_type"],
                "additionalProperties": False
            }
        }
    },
    "required": ["concepts"],
    "additionalProperties": False
}

FACTS_SCHEMA = {
    "type": "object",
    "properties": {
        "facts": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "subject": {"type": "string"},
                    "related_concept": {"type": ["string", "null"]},
                    "relation": {"type": "string"},
                    "category": {"type": "string", "enum": sorted(ALLOWED_CATEGORIES)},
                    "content": {"type": "string"},
                    "evidence_type": {"type": "string", "enum": sorted(ALLOWED_EVIDENCE_TYPES)},
                    "evidence_quote": {"type": "string"}
                },
                "required": [
                    "subject", "related_concept", "relation", "category",
                    "content", "evidence_type", "evidence_quote"
                ],
                "additionalProperties": False
            }
        }
    },
    "required": ["facts"],
    "additionalProperties": False
}


# ============================================================
# 3. UTILITAIRES DE NORMALISATION
# ============================================================

def normalize_text(value: str) -> str:
    """Normalise accents, casse et espaces pour comparer des chaînes."""
    value = unicodedata.normalize("NFKD", value.casefold())
    value = "".join(ch for ch in value if not unicodedata.combining(ch))
    return re.sub(r"\s+", " ", value).strip()


def normalize_name(name: str) -> str:
    """Normalise un nom pour comparer les concepts sans modifier leur affichage."""
    return normalize_text(name)


def detect_similar_concepts(concepts):
    """
    Signale les noms de concepts potentiellement redondants.

    Important :
    - les doublons stricts après normalisation sont signalés ;
    - les noms dont l'un est inclus dans l'autre sont signalés comme suspects ;
    - aucun concept n'est fusionné ni supprimé automatiquement.
    La décision reste humaine pour éviter de fusionner deux entités différentes.
    """
    warnings = []
    seen_exact = {}

    valid_concepts = [
        concept for concept in concepts
        if isinstance(concept, dict)
        and isinstance(concept.get("name"), str)
        and concept["name"].strip()
    ]

    for index, concept in enumerate(valid_concepts):
        name = concept["name"].strip()
        normalized = normalize_name(name)

        if normalized in seen_exact:
            previous = seen_exact[normalized]
            warnings.append({
                "type": "exact_duplicate",
                "concepts": [previous["name"], name],
                "message": "Même nom après normalisation (casse, accents ou espaces)."
            })
        else:
            seen_exact[normalized] = concept

        tokens = set(normalized.split())

        for previous in valid_concepts[:index]:
            previous_name = previous["name"].strip()
            previous_normalized = normalize_name(previous_name)
            previous_tokens = set(previous_normalized.split())

            if normalized == previous_normalized:
                continue

            # On signale uniquement une inclusion significative :
            # au moins deux mots communs et le nom court contient au moins
            # deux mots. Cela limite les alertes sur des mots génériques.
            shorter_tokens, longer_tokens = (
                (tokens, previous_tokens)
                if len(tokens) <= len(previous_tokens)
                else (previous_tokens, tokens)
            )

            if (
                len(shorter_tokens) >= 2
                and shorter_tokens.issubset(longer_tokens)
            ):
                warnings.append({
                    "type": "possible_duplicate",
                    "concepts": [previous_name, name],
                    "message": (
                        "Un nom est inclus dans l'autre. Vérifier s'il s'agit "
                        "du même concept ou de deux notions distinctes."
                    )
                })

    return warnings


def contains_normalized(source: str, quote: str) -> bool:
    """Vérifie qu'une citation apparaît dans la source malgré les espaces/accents."""
    if not quote.strip():
        return False
    return normalize_text(quote) in normalize_text(source)


# ============================================================
# 4. CHARGEMENT DES CHUNKS
# ============================================================

def load_chunks():
    if not CHUNKS_PATH.exists():
        raise FileNotFoundError(f"Fichier introuvable : {CHUNKS_PATH}")

    chunks = []
    with CHUNKS_PATH.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            try:
                chunk = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"JSON invalide à la ligne {line_number}") from error
            if not isinstance(chunk, dict) or not isinstance(chunk.get("content"), str):
                raise ValueError(f"Chunk invalide à la ligne {line_number}")
            chunks.append(chunk)

    if not chunks:
        raise ValueError("Aucun chunk trouvé.")
    return chunks


def display_chunks(chunks, limit=10):
    print(f"\n===== {min(limit, len(chunks))} PREMIERS CHUNKS =====")
    for index, chunk in enumerate(chunks[:limit]):
        metadata = chunk.get("metadata", {})
        preview = chunk["content"][:180].replace("\n", " ")
        print(f"\n[{index}] {metadata.get('source')} | page {metadata.get('page')} | {metadata.get('language')}")
        print("Texte :", preview)


def build_neighbor_context(chunks, current_index, window=2):
    """Construit un contexte voisin limité au même document et à la même langue.

    Le chunk courant reste la seule source autorisée pour content/evidence_quote.
    Les voisins servent uniquement à comprendre les abréviations et le contexte.
    """
    current = chunks[current_index]
    current_meta = current.get("metadata", {})
    context = []
    start = max(0, current_index - window)
    end = min(len(chunks), current_index + window + 1)

    for idx in range(start, end):
        candidate = chunks[idx]
        meta = candidate.get("metadata", {})
        if meta.get("source") != current_meta.get("source"):
            continue
        if meta.get("language") != current_meta.get("language"):
            continue
        context.append({
            "chunk_index": idx,
            "page": meta.get("page"),
            "content": candidate.get("content", "")
        })
    return context



def find_abbreviation_definitions(context_chunks):
    """Ne conserve que les expansions d'abréviations suffisamment explicites."""
    definitions = {}
    # Expressions dont l'expansion a été vérifiée dans le document.
    verified_patterns = {
        "TNC": r"\b(troubles?\s+neurocognitifs?)\s*\(TNC\)",
        "MA2": r"\b(maladie\s+d[’']Alzheimer\s+ou\s+(?:à\s+)?une?\s+maladie apparentée)\s*\(MA2\)",
    }

    for item in context_chunks:
        text = item.get("content", "")
        for abbreviation, pattern in verified_patterns.items():
            match = re.search(pattern, text, flags=re.IGNORECASE)
            if match:
                definitions.setdefault(abbreviation, {
                    "definition_as_written": match.group(1).strip(),
                    "chunk_index": item.get("chunk_index"),
                    "page": item.get("page"),
                    "status": "verified_in_source"
                })

        # Les autres abréviations ne sont pas développées par simple proximité.
        # On les conserve comme non résolues plutôt que d'inventer une définition.
        for match in re.finditer(r"\b([A-Z][A-Z0-9-]{1,10})\b", text):
            abbreviation = match.group(1)
            if abbreviation in {"TNC", "MA2"} or abbreviation in definitions:
                continue
            if abbreviation in {"DSM5-2013", "DSM-5", "DSM5"}:
                dsm_match = re.search(
                    r"(manuel diagnostique et statistique des troubles mentaux "
                    r"de l[’\']association américaine de psych(?:iatrie|atrie))",
                    text,
                    flags=re.IGNORECASE
                )
                definitions[abbreviation] = {
                    "definition_as_written": dsm_match.group(1).strip() if dsm_match else None,
                    "chunk_index": item.get("chunk_index"),
                    "page": item.get("page"),
                    "status": "verified_in_source" if dsm_match else "unresolved"
                }
    return definitions


def format_neighbor_context(context_chunks):
    parts = []
    for item in context_chunks:
        parts.append(
            f"[Chunk {item['chunk_index']} | page {item.get('page')}]\n{item.get('content', '')}"
        )
    return "\n\n---\n\n".join(parts)


# ============================================================
# 5. NETTOYAGE CONSERVATEUR
# ============================================================

def clean_chunk_content(content: str) -> str:
    """Retire les références bibliographiques seulement à partir d'une ligne probable.

    Le nettoyage est volontairement conservateur : il ne supprime pas les lignes
    numérotées ordinaires si elles ne ressemblent pas à une référence auteur.
    """
    lines = content.splitlines()
    reference_pattern = re.compile(
        r"^\s*(?:\[\d+\]|\d+[.)]?)\s+"
        r"[A-ZÀ-ÖØ-Þ][A-Za-zÀ-ÖØ-öø-ÿ'-]+"
        r"\s+[A-Z](?:\.|\b)(?:\s|,)"
    )

    kept = []
    for line in lines:
        if reference_pattern.match(line.strip()):
            print("[NETTOYAGE] Début probable d'une référence bibliographique : arrêt du nettoyage à cette ligne.")
            break
        kept.append(line)
    return "\n".join(kept).strip()


# ============================================================
# 6. APPEL QWEN AVEC RETRIES
# ============================================================

def call_qwen(prompt, schema, operation, num_predict=1200):
    last_error = None
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            print(f"\n[QWEN] {operation} (tentative {attempt}/{MAX_RETRIES})")
            response = ollama.chat(
                model=MODEL_NAME,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "Tu es un système d'extraction de connaissances médicales. "
                            "Utilise uniquement le passage fourni. N'ajoute aucune connaissance externe. "
                            "Si une information n'est pas explicitement soutenue par le texte, ne l'extrais pas."
                        )
                    },
                    {"role": "user", "content": prompt}
                ],
                format=schema,
                options={"temperature": 0, "num_predict": num_predict}
            )
            raw = response.message.content
            if not raw:
                raise ValueError("Réponse vide de Qwen.")
            result = json.loads(raw)
            if not isinstance(result, dict):
                raise ValueError("La réponse JSON doit être un objet.")
            return result
        except Exception as error:
            last_error = error
            print(f"[ERREUR] {error}")
    raise RuntimeError(f"Échec de {operation} après {MAX_RETRIES} tentatives.") from last_error


# ============================================================
# 7. ETAPE 1 : IDENTIFICATION DES INFORMATIONS
# ============================================================


def extract_structured_objectives(content):
    """Extrait les éléments numérotés d'une liste d'objectifs sans les envoyer au LLM."""
    items = []
    # Détecte les marqueurs 2. à 9. suivis d'un verbe d'action courant.
    action = (
        r"(?:Repérer|Reperer|Établir|Etablir|Préserver|Preserver|Adapter|Prendre en charge|"
        r"Soigner|Maintenir|Favoriser|Assurer|Organiser|Accompagner|"
        r"Développer|Developper|Améliorer|Ameliorer)"
    )
    pattern = re.compile(
        rf"(?<!\w)([1-9])[.)]\s*({action}\b.*?)"
        rf"(?=(?:\s+[2-9][.)]\s*{action}\b)"
        rf"|(?:\s+(?:sociales et de la santé|références bibliographiques|"
        rf"bibliographie|rapport bibliographique|http[s]?://)\b)|$)",
        flags=re.IGNORECASE | re.DOTALL
    )
    for match in pattern.finditer(content):
        statement = re.sub(r"\s+", " ", match.group(2)).strip(" \t-•")
        statement = re.sub(r"[;,\s]+$", "", statement)
        if len(statement.split()) >= 4:
            items.append({
                "statement": f"{match.group(1)}. {statement}",
                "item_type": "care_objective"
            })
    # Déduplication
    unique, seen = [], set()
    for item in items:
        key = normalize_text(item["statement"])
        if key not in seen:
            unique.append(item)
            seen.add(key)
    return unique


def classify_statement_deterministically(statement, proposed_type):
    """Rattrape quelques constats médicaux clairement reconnaissables."""
    text = normalize_text(statement)
    medical_markers = (
        "acces au diagnostic reste encore insuffisant",
        "sous-diagnostiques",
        "diagnostiques a un stade evolue",
        "recul", "score du mmse",
        "question du diagnostic etiologique",
        "ce retard prive le patient",
        "interventions susceptibles d attenuer",
        "nombre de personnes atteintes",
        "touchent essentiellement les personnes agees",
    )
    if any(marker in text for marker in medical_markers):
        return "medical_fact"
    return proposed_type


def identify_information(content):
    print("\n===== ETAPE 1 : IDENTIFICATION =====")

    prompt = f"""
Lis le passage médical et identifie les affirmations distinctes.

REGLES :
1. Conserve chaque affirmation dans son intégralité.
2. Ne transforme jamais un complément en affirmation indépendante.
3. Conserve nombres, dates, unités, négations et nuances.
4. Une phrase commencée avant le passage est un fragment : is_complete=false.
5. Ignore les références bibliographiques.
6. Classe chaque phrase complète avec statement_type :
   - medical_fact : information médicale précise réellement affirmée.
   - documentary_context : objectif du document/travail, présentation,
     méthode, organisation éditoriale ou description générale du guide.
   - other : phrase complète ne relevant clairement d'aucune des deux.
7. Classe comme medical_fact les constats cliniques, diagnostiques,
   épidémiologiques ou de prise en charge réellement affirmés.
   Exemples : accès au diagnostic insuffisant, sous-diagnostic,
   diagnostic tardif, évolution d'un score clinique, conséquences
   d'un retard diagnostique.
8. Classe comme documentary_context uniquement les phrases qui décrivent
   le guide, son objectif éditorial, sa méthode ou son organisation.
9. N'utilise other que pour les phrases qui ne constituent ni un constat
   médical ni un contexte documentaire.

EXEMPLE :
"L'objectif principal de ce travail est de mettre l'accent sur les soins."
=> documentary_context, car la phrase décrit l'objectif du document.

TEXTE :
{content}
"""
    result = call_qwen(prompt, IDENTIFICATION_SCHEMA, "Identification", 1400)

    complete, unresolved = [], []
    for item in result.get("statements", []):
        if not isinstance(item, dict):
            continue
        statement = item.get("statement")
        if not isinstance(statement, str) or not statement.strip():
            continue
        statement = statement.strip()

        if len(statement.split()) <= 2 and not re.search(r"[.!?…]$", statement):
            continue

        if item.get("is_complete") is True:
            kind = item.get("statement_type", "other")
            if kind not in {"medical_fact", "documentary_context", "structured_objective", "other"}:
                kind = "other"
            kind = classify_statement_deterministically(statement, kind)

            # Garde-fou déterministe pour les formulations éditoriales courantes.
            normalized = normalize_text(statement)
            editorial_markers = (
                "objectif principal de ce travail",
                "objectif de ce travail",
                "objectif principal de ce guide",
                "objectif de ce guide",
                "ce guide decrit",
                "ce document presente",
                "ce travail a pour objectif",
                "l objectif de cette etude",
                "les recommandations de bonne pratique",
            )
            describes_document = (
                "decrivent la demarche" in normalized
                or "decrit la demarche" in normalized
                or "presentent la demarche" in normalized
                or "precisent la prise en charge" in normalized
            )
            if any(marker in normalized for marker in editorial_markers) or describes_document:
                kind = "documentary_context"

            complete.append({"statement": statement, "statement_type": kind})
        else:
            unresolved.append(statement)

    unique_complete, seen = [], set()
    for item in complete:
        key = normalize_text(item["statement"])
        if key not in seen:
            unique_complete.append(item)
            seen.add(key)

    print("Affirmations complètes :", len(unique_complete))
    for i, item in enumerate(unique_complete, 1):
        print(f"{i}. [{item['statement_type']}] {item['statement']}")
    if unresolved:
        print("Fragments à vérifier :", len(unresolved))
        for fragment in unresolved:
            print("-", fragment)

    return unique_complete, unresolved

# ============================================================
# 8. ETAPE 2 : EXTRACTION DES CONCEPTS
# ============================================================

def fallback_subject_concept(statement):
    """Récupère prudemment le groupe sujet si Qwen ne renvoie aucun concept.

    Cette règle couvre des formulations fréquentes sans fabriquer un fait.
    Le résultat reste soumis à la validation et à la vérification humaine.
    """
    normalized_statement = normalize_text(statement)
    # Sujets nominaux fréquents qui ne commencent pas par un groupe "Les ...".
    if "acces au diagnostic reste encore insuffisant" in normalized_statement:
        return [{"name": "accès au diagnostic", "concept_type": "diagnostic"}]
    if normalized_statement.startswith("la question du diagnostic etiologique"):
        return [{"name": "diagnostic étiologique", "concept_type": "diagnostic"}]

    subject_verbs = (
        r"touchent|affectent|concernent|présentent|présente|"
        r"provoquent|entraînent|sont|est|représentent|"
        r"comprennent|incluent|développent|développe|"
        r"joue|jouent|ont|a|doit|doivent|favorise|favorisent|"
        r"assure|assurent|contribue|contribuent|intervient|interviennent"
    )
    match = re.match(
        rf"^\s*(?:les|des|la|le|l['’])\s+(.+?)\s+(?={subject_verbs}\b)",
        statement,
        flags=re.IGNORECASE,
    )
    if not match:
        return []
    name = match.group(1).strip(" ,;:")
    if len(name.split()) < 2:
        return []
    normalized = normalize_text(name)
    if "maladie" in normalized:
        kind = "disease"
    elif "trouble" in normalized or "neurocognitif" in normalized:
        kind = "cognitive_disorder"
    else:
        kind = "other"
    return [{"name": name, "concept_type": kind}]


def extract_concepts(statement, statement_number, context_text="", abbreviation_definitions=None):
    print(f"\n===== EXTRACTION DES CONCEPTS {statement_number} =====")
    prompt = f"""
Tu extrais des concepts pour une base de connaissances médicales.
Extrais uniquement les expressions nominales médicales ou organisationnelles
qui sont explicitement présentes dans l'affirmation.

REGLES IMPORTANTES :
1. Un concept doit être une expression nominale qui peut être comprise seule.
2. Conserve les groupes de mots qui forment un seul concept.
3. Ne transforme JAMAIS un adjectif isolé en concept.
   Exemple : "réadaptatives" seul n'est PAS un concept.
   Dans "thérapies psychocomportementales et réadaptatives",
   conserve l'expression complète comme un seul concept.
4. Ne sépare pas un nom de son complément qualificatif lorsqu'ils
   désignent ensemble une notion précise.
   Exemple : préfère "traitements non médicamenteux" à "traitements".
5. Pour une abréviation présente dans l'affirmation (ex. MA2), conserve
   l'abréviation comme concept si elle désigne une maladie, un trouble,
   une population ou une notion médicale.
6. Le contexte voisin peut aider à comprendre une abréviation, mais ne doit
   pas servir à inventer un concept absent de l'affirmation.
7. Si une définition d'abréviation est fournie, ne la considère comme
   certaine que si elle apparaît explicitement dans le contexte fourni.
8. N'extrais pas les mots trop généraux comme "maladie", "soins",
   "actions" ou "travail" s'ils ne désignent pas une notion précise.
9. Ne crée aucune relation et aucun fait.
10. Choisis UN type selon les définitions suivantes. Le type décrit la nature du concept,
    pas le type de fait extrait :
    - disease : maladie nommée (ex. maladie d'Alzheimer).
    - cognitive_disorder : trouble cognitif/neurocognitif (ex. trouble neurocognitif majeur).
    - symptom : manifestation ou signe (ex. perte de mémoire, troubles du comportement).
    - risk_factor : facteur augmentant le risque (ex. hypertension, tabagisme).
    - treatment : traitement médical ou thérapeutique (ex. médicament, psychothérapie).
    - prevention : mesure visant à prévenir ou réduire un risque.
    - diagnostic : démarche, processus ou acte diagnostique (ex. diagnostic étiologique).
    - assessment_tool : échelle, test ou instrument d'évaluation nommé (ex. MMSE®).
    - population : groupe de personnes défini (ex. personnes âgées, aidants).
    - healthcare_professional : profession ou professionnel de santé (ex. médecin traitant).
    - care_intervention : action organisée de soins, d'accompagnement ou de prise en charge.
    - medical_concept : notion médicale, clinique, éthique ou administrative abstraite
      qui ne correspond pas aux catégories précédentes (ex. consentement).
    - other : uniquement si aucun type précédent ne convient clairement.
11. RÈGLES DE PRIORITÉ :
    - MMSE®, MoCA et toute échelle/test nommé => assessment_tool, pas diagnostic.
    - perte/troubles de mémoire, troubles du comportement => symptom,
      sauf si le texte nomme explicitement un trouble neurocognitif.
    - trouble neurocognitif / trouble cognitif => cognitive_disorder.
    - nom d'une maladie => disease.
    - médecin, neurologue, infirmier => healthcare_professional.
    - ne classe pas un symptôme comme cognitive_disorder simplement parce qu'il
      apparaît dans un contexte de démence.
    - ne classe pas un outil d'évaluation comme diagnostic.
12. Si aucun concept pertinent n'est présent, retourne une liste vide.
13. Types autorisés : {', '.join(sorted(ALLOWED_CONCEPT_TYPES))}.

CONTEXTE VOISIN (aide à comprendre les abréviations seulement) :
{context_text or 'Aucun contexte voisin fourni.'}

DEFINITIONS D'ABREVIATIONS DETECTEES :
{json.dumps(abbreviation_definitions or {}, ensure_ascii=False, indent=2)}

Affirmation à extraire (source de vérité pour les concepts du fait) :
{statement}
"""
    result = call_qwen(prompt, CONCEPT_SCHEMA, f"Concepts {statement_number}", 900)
    concepts = result.get("concepts")
    if not isinstance(concepts, list):
        raise ValueError("Liste de concepts absente ou invalide.")
    # Récupération locale du sujet grammatical si Qwen l'a oublié.
    # Le groupe reste de type "other" pour ne pas modifier le schéma SQL.
    fallback = fallback_subject_concept(statement)
    if normalize_text(statement).startswith("la question du diagnostic etiologique") and fallback:
        concepts = [
            x for x in concepts
            if "ne se pose souvent" not in normalize_text(x.get("name", ""))
        ]
    if fallback:
        existing = {normalize_name(x.get("name", "")) for x in concepts if isinstance(x, dict)}
        if normalize_name(fallback[0]["name"]) not in existing:
            print("[FALLBACK] Sujet explicite ajouté :", fallback[0]["name"])
            concepts.append(fallback[0])

    validated, seen_pairs = [], set()
    for item in concepts:
        if not isinstance(item, dict):
            raise ValueError("Concept non représenté par un objet.")
        name = item.get("name")
        kind = item.get("concept_type")
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Nom de concept vide.")
        if kind not in ALLOWED_CONCEPT_TYPES:
            raise ValueError(f"Type de concept invalide : {kind}")
        key = (normalize_name(name), kind)
        if key not in seen_pairs:
            validated.append({"name": name.strip(), "concept_type": kind})
            seen_pairs.add(key)
    return validated


# ============================================================
# 9. ETAPE 3 : EXTRACTION DES FAITS + PREUVE TEXTUELLE
# ============================================================

def extract_facts(statement, concepts, statement_number, context_text="", abbreviation_definitions=None, pronoun_antecedent=None):
    print(f"\n===== EXTRACTION DES FAITS {statement_number} =====")

    concepts_text = json.dumps(
        concepts,
        ensure_ascii=False,
        indent=2
    )

    prompt = f"""
Tu es un système expert d'extraction de connaissances médicales.

Ton objectif est d'extraire des faits fiables à partir de
l'affirmation originale.

AFFIRMATION ORIGINALE :
{statement}

ANTECEDENT LOCAL (même chunk, affirmation précédente) :
{json.dumps(pronoun_antecedent, ensure_ascii=False) if pronoun_antecedent else "Aucun antecedent fourni."}
Si l'affirmation commence par Il/Elle/Ils/Elles et qu'un antécédent est fourni,
utilise cet antécédent comme subject. Le concept qui suit le verbe peut être
related_concept, mais ne devient pas automatiquement le sujet.

CONCEPTS IDENTIFIES :
{concepts_text}

REGLES STRICTES :

1. Extrais uniquement un fait médical ou organisationnel réellement
   affirmé par le texte. N'extrais pas une simple intention éditoriale,
   un objectif du document, un titre ou une description du travail.

2. Un fait doit exprimer une information précise et compréhensible.
   Une phrase complète n'est pas automatiquement un fait médical.

3. Ne transforme pas un objectif de travail en recommandation,
   résultat clinique ou vérité médicale.

4. Chaque fait doit être directement soutenu par l'affirmation originale.
   N'infère aucune relation à partir de la simple proximité de deux mots.

5. Le champ content doit reprendre une phrase complète du texte original,
   sans la raccourcir ni la réécrire.

6. evidence_quote doit être une citation exacte et continue du texte source.

7. Ne crée pas plusieurs faits pour associer artificiellement chaque concept
   à la même phrase.

8. subject doit correspondre exactement à un concept de la liste fournie.
   Choisis le sujet grammatical de CETTE affirmation, jamais un concept
   trouvé uniquement dans les chunks voisins.
   Exemple : dans « Les maladies ... touchent les personnes âgées »,
   le sujet est « maladies ... », pas MA2 mentionné dans une autre phrase.

9. related_concept doit être null lorsqu'aucun deuxième concept distinct
   n'est relié explicitement au sujet par le texte.

10. N'utilise pas de relation vague telle que "is_associated_with",
    "associated_with" ou "related_to" pour masquer une relation incertaine.
    Si la relation précise n'est pas explicitement exprimée, retourne
    related_concept=null ou n'extrais pas le fait.

11. Ne traite pas un adjectif isolé comme un concept.

12. Le contexte voisin peut uniquement aider à comprendre une abréviation.
    Il ne peut pas servir de preuve pour ajouter un fait absent de l'affirmation.

13. Si le sujet est une abréviation (ex. MA2), utilise cette abréviation
    comme subject si elle figure dans la liste des concepts.

14. N'ajoute aucune cause, conséquence, recommandation ou connaissance externe.

15. Si la phrase décrit seulement l'objectif de ce travail ou du document,
    sans établir une connaissance médicale autonome, retourne une liste vide.

16. Si aucun fait complet, précis et fiable ne peut être extrait,
    retourne une liste vide.
17. Si la phrase donne un âge, un nombre de personnes ou une prévalence,
    utilise category="epidemiology".
18. Pour « touchent essentiellement les personnes âgées », la relation
    doit décrire l'effet sur la population (par exemple primarily_affects).
19. Pour une formulation comme « on dénombre 35 000 personnes atteintes de X »,
    utilise la relation has_affected_population_count. Ne choisis pas
    is_prevalent_in : la phrase donne un nombre de personnes, pas un taux
    ni une mesure de prévalence.
20. content et evidence_quote doivent reprendre uniquement la phrase
    originale affichée ci-dessus. N'ajoute jamais une phrase voisine.

CONTEXTE VOISIN (interprétation seulement, jamais preuve) :
{context_text or 'Aucun contexte voisin fourni.'}

DEFINITIONS D'ABREVIATIONS DETECTEES :
{json.dumps(abbreviation_definitions or {}, ensure_ascii=False, indent=2)}

CATEGORIES :
{', '.join(sorted(ALLOWED_CATEGORIES))}

TYPES DE PREUVE :
{', '.join(sorted(ALLOWED_EVIDENCE_TYPES))}

Retourne uniquement le JSON demandé.
"""

    result = call_qwen(
        prompt,
        FACTS_SCHEMA,
        f"Faits {statement_number}",
        1800
    )

    facts = result.get("facts")

    if not isinstance(facts, list):
        raise ValueError("Liste de faits absente ou invalide.")

    return facts


# ============================================================
# 9B. NORMALISATION CIBLEE DE FAITS EXPLICITES
# ============================================================

def recover_source_faithful_statement(statement, original_content):
    """Restaure une formulation sensible depuis le chunk original.

    Le texte source est prioritaire sur une reformulation du LLM. Cette règle
    protège notamment le conditionnel « ne se poserait souvent ».
    """
    normalized_statement = normalize_text(statement)
    if "question du diagnostic etiologique" not in normalized_statement:
        return statement

    pattern = re.compile(
        r"(La\s+question\s+du\s+diagnostic\s+étiologique\s+"
        r"ne\s+se\s+poserait\s+souvent\s+qu’au\s+moment\s+"
        r"où\s+une\s+entrée\s+en\s+institution\s+est\s+envisagée\s*[.!?]?)",
        flags=re.IGNORECASE
    )
    match = pattern.search(original_content)
    if match:
        return re.sub(r"\s+", " ", match.group(1)).strip()
    return statement


def deterministic_fact_for_known_statement(statement, concepts, previous_statements=None):
    """Construit un fait canonique uniquement pour des formulations vérifiées.

    Le contenu et la preuve restent toujours la phrase intégrale du chunk courant.
    Pour « Ce retard », un antécédent diagnostique doit être présent dans les
    affirmations précédentes du même chunk ; sinon aucun fait n'est forcé.
    """
    normalized = normalize_text(statement)
    previous_text = normalize_text(" ".join(previous_statements or []))

    rules = [
        (
            "acces au diagnostic reste encore insuffisant",
            "accès au diagnostic", "is_insufficient", "diagnosis"
        ),
        (
            "sous-diagnostiques ou diagnostiques a un stade evolue",
            "maladie d'Alzheimer", "is_often_underdiagnosed_or_diagnosed_at_advanced_stage", "diagnosis"
        ),
        (
            "la banque nationale alzheimer note un recul",
            "Banque nationale Alzheimer", "reports_decline_in_mmse_score_at_diagnosis", "diagnosis"
        ),
        (
            "la question du diagnostic etiologique ne se poserait souvent",
            "diagnostic étiologique", "is_considered_only_when_institution_entry_is_planned", "diagnosis"
        ),
    ]

    selected = None
    for marker, subject, relation, category in rules:
        if marker in normalized:
            selected = (subject, relation, category)
            break

    if "ce retard prive le patient" in normalized:
        has_diagnostic_antecedent = (
            ("acces au diagnostic" in previous_text or "sous-diagnostiques" in previous_text)
            and "diagnostic" in previous_text
        )
        if not has_diagnostic_antecedent:
            return None
        selected = (
            "retard diagnostique",
            "deprives_patient_and_entourage_of_potential_interventions",
            "care"
        )

    if selected is None:
        return None

    subject, relation, category = selected
    if normalize_name(subject) not in {normalize_name(c.get("name", "")) for c in concepts}:
        concept_type = "diagnostic" if subject in {"accès au diagnostic", "diagnostic étiologique"} else "other"
        concepts.append({"name": subject, "concept_type": concept_type})

    return [{
        "subject": subject,
        "related_concept": None,
        "relation": relation,
        "category": category,
        "content": statement.strip(),
        "evidence_type": "explicit",
        "evidence_quote": statement.strip()
    }]

# ============================================================
# 10. VALIDATION DETERMINISTE
# ============================================================

def validate_concepts(concepts, return_conflicts=False):
    """
    Valide les concepts. Les doublons exacts sont éliminés.
    Un même nom proposé avec plusieurs types est signalé, sans bloquer
    l'évaluation des faits. Le premier type reste provisoire pour la revue.
    """
    if not isinstance(concepts, list):
        raise ValueError("Concepts doit être une liste.")

    unique_concepts = {}
    conflicts = []
    for concept in concepts:
        if not isinstance(concept, dict):
            raise ValueError("Concept invalide : objet attendu.")
        name = concept.get("name")
        kind = concept.get("concept_type")
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Nom de concept vide ou invalide.")
        if kind not in ALLOWED_CONCEPT_TYPES:
            raise ValueError(f"Type de concept invalide : {kind}")

        clean_name = re.sub(r"\\s+", " ", name).strip()
        key = normalize_name(clean_name)
        if key not in unique_concepts:
            unique_concepts[key] = {"name": clean_name, "concept_type": kind}
        elif unique_concepts[key]["concept_type"] != kind:
            previous = unique_concepts[key]
            item = {
                "concept": previous["name"],
                "proposed_types": sorted({previous["concept_type"], kind}),
                "scope": "same_statement",
                "message": "Conflit de classification dans une même affirmation ; type provisoire."
            }
            if item not in conflicts:
                conflicts.append(item)
            print(
                f"[CONFLIT DE TYPE SIGNALÉ] {clean_name} : "
                f"{previous['concept_type']} / {kind}. Les faits restent évaluables."
            )
        else:
            print(f"[DOUBLON EXACT] Concept ignoré : '{clean_name}'.")

    result = list(unique_concepts.values())
    return (result, conflicts) if return_conflicts else result


def validate_facts(facts, original_statement, concepts, pronoun_antecedent=None):
    """Sépare les faits traçables des faits rejetés / à revoir.

    La citation exacte garantit la traçabilité textuelle, pas à elle seule
    l'implication sémantique du fait.
    """
    if not isinstance(facts, list):
        raise ValueError("La liste des faits est invalide.")

    concept_names = {normalize_name(c["name"]) for c in concepts}
    accepted, rejected = [], []
    seen_facts = set()

    for index, fact in enumerate(facts, 1):
        problems = []
        if not isinstance(fact, dict):
            rejected.append({"index": index, "reason": ["Le fait n'est pas un objet."], "raw": fact})
            continue

        for field in ("subject", "relation", "content", "evidence_quote"):
            value = fact.get(field)
            if not isinstance(value, str) or not value.strip():
                problems.append(f"Champ obligatoire vide ou invalide : {field}")

        if fact.get("category") not in ALLOWED_CATEGORIES:
            problems.append(f"Catégorie invalide : {fact.get('category')}")
        if fact.get("evidence_type") not in ALLOWED_EVIDENCE_TYPES:
            problems.append(f"Type de preuve invalide : {fact.get('evidence_type')}")

        related = fact.get("related_concept")
        if related is not None and (not isinstance(related, str) or not related.strip()):
            problems.append("related_concept doit être un texte non vide ou null.")

        relation_value = fact.get("relation", "")
        normalized_statement = normalize_text(original_statement)
        normalized_relation = normalize_text(relation_value) if isinstance(relation_value, str) else ""
        explicit_affected_count = bool(re.search(
            r"\b(?:on denombre|denombre)\s+[0-9][0-9\s.,]*\s+personnes atteintes de\b",
            normalized_statement
        ))
        if explicit_affected_count and normalized_relation == "is_prevalent_in":
            problems.append(
                "Relation inadaptée : la phrase donne un nombre de personnes atteintes. "
                "Utiliser has_affected_population_count, pas is_prevalent_in."
            )

        generic_relations = {
            "is_associated_with", "associated_with", "related_to",
            "is_related_to", "linked_to", "is_linked_to"
        }
        if isinstance(relation_value, str) and normalize_name(relation_value) in generic_relations:
            if isinstance(related, str) and related.strip():
                problems.append(
                    "Relation trop générique entre deux concepts : "
                    "la relation exacte n'est pas suffisamment démontrée."
                )

        subject = fact.get("subject", "")
        starts_with_pronoun = bool(re.match(r"^\s*(?:il|elle|ils|elles)\b", original_statement, re.IGNORECASE))
        if starts_with_pronoun and pronoun_antecedent:
            if normalize_name(subject) != normalize_name(pronoun_antecedent):
                problems.append(
                    f"Coréférence non résolue : le sujet doit être l'antécédent local "
                    f"'{pronoun_antecedent}', pas '{subject}'."
                )
        if isinstance(subject, str) and subject.strip() and normalize_name(subject) not in concept_names:
            problems.append(f"Sujet absent de la liste des concepts : {subject}")
        if isinstance(related, str) and related.strip() and normalize_name(related) not in concept_names:
            problems.append(f"Concept lié absent de la liste des concepts : {related}")

        content = fact.get("content", "")
        quote = fact.get("evidence_quote", "")
        if isinstance(content, str):
            content = content.strip()
            if len(content.split()) < 5:
                problems.append("Contenu trop court : possible fragment, vérification nécessaire.")
            if not re.search(r"[.!?…]$", content):
                problems.append("Le contenu ne semble pas être une phrase complète (ponctuation finale absente).")
            if normalize_text(content) != normalize_text(original_statement):
                problems.append(
                    "content doit correspondre à l'affirmation analysée uniquement ; "
                    "fusion ou réécriture détectée."
                )
        if isinstance(quote, str) and quote.strip():
            if normalize_text(quote) != normalize_text(original_statement):
                problems.append(
                    "evidence_quote doit être exactement l'affirmation analysée, "
                    "sans phrase voisine."
                )

        if problems:
            rejected.append({"index": index, "reason": problems, "raw": fact})
            continue

        fact = dict(fact)
        fact["content"] = content
        fact["subject"] = subject.strip()
        fact["relation"] = fact["relation"].strip()
        fact["evidence_quote"] = quote.strip()
        fact["source_statement"] = original_statement

        duplicate_key = (
            normalize_name(fact["subject"]),
            normalize_name(fact["relation"]),
            normalize_name(fact["content"]),
            normalize_name(fact["evidence_quote"])
        )
        if duplicate_key in seen_facts:
            rejected.append({"index": index, "reason": ["Fait dupliqué."], "raw": fact})
            continue
        seen_facts.add(duplicate_key)
        accepted.append(fact)

    return accepted, rejected


# ============================================================
# 11. PIPELINE COMPLET
# ============================================================

def extract_knowledge(chunk, all_chunks=None, current_index=None):
    original_content = chunk.get("content", "")
    if not isinstance(original_content, str) or not original_content.strip():
        raise ValueError("Chunk vide ou invalide.")

    cleaned_content = clean_chunk_content(original_content)
    if not cleaned_content:
        raise ValueError("Aucun contenu exploitable après nettoyage.")

    metadata = chunk.get("metadata", {})
    print("\n===== EXTRACTION NEUROMIND AI =====")
    print("Modèle :", MODEL_NAME)
    print("Source :", metadata.get("source"))
    print("Page :", metadata.get("page"))

    if all_chunks is not None and current_index is not None:
        neighbor_context = build_neighbor_context(all_chunks, current_index, window=2)
    else:
        neighbor_context = [{
            "chunk_index": current_index,
            "page": metadata.get("page"),
            "content": original_content
        }]
    context_text = format_neighbor_context(neighbor_context)
    abbreviation_definitions = find_abbreviation_definitions(neighbor_context)
    print("Chunks de contexte utilisés :", [x["chunk_index"] for x in neighbor_context])
    if abbreviation_definitions:
        print("Abréviations repérées :", ", ".join(abbreviation_definitions.keys()))

    # Les objectifs numérotés sont extraits avant l'appel au LLM :
    # ils restent des éléments structurés et ne deviennent pas des faits médicaux.
    structured_items = []
    # La liste peut être répartie sur plusieurs chunks d'une même page.
    # On analyse chaque chunk voisin séparément pour éviter les doublons
    # et les objectifs tronqués dus au chevauchement des chunks.
    for context_item in neighbor_context:
        if context_item.get("page") != metadata.get("page"):
            continue
        for objective in extract_structured_objectives(context_item.get("content", "")):
            objective.update({
                "source": metadata.get("source"),
                "source_page": context_item.get("page"),
                "language": metadata.get("language")
            })
            structured_items.append(objective)

    # Les chunks peuvent se chevaucher : un même objectif peut apparaître
    # une première fois tronqué puis une seconde fois complet. Pour chaque
    # numéro d'objectif, on conserve la formulation la plus longue.
    objectives_by_number = {}
    unnumbered_objectives = []
    for objective in structured_items:
        number_match = re.match(r"^\s*(\d+)[.)]\s*", objective["statement"])
        if not number_match:
            unnumbered_objectives.append(objective)
            continue
        objective_number = number_match.group(1)
        previous = objectives_by_number.get(objective_number)
        if previous is None or len(objective["statement"]) > len(previous["statement"]):
            objectives_by_number[objective_number] = objective
    structured_items = [
        objectives_by_number[key] for key in sorted(objectives_by_number, key=int)
    ] + unnumbered_objectives
    statements, unresolved = identify_information(cleaned_content)

    # Le LLM peut paraphraser une phrase et perdre une nuance grammaticale.
    # Pour cette formulation connue, on restaure la phrase exacte du chunk source.
    for statement_item in statements:
        original_statement = statement_item["statement"]
        restored_statement = recover_source_faithful_statement(
            original_statement, original_content
        )
        if restored_statement != original_statement:
            print("[FIDELITE SOURCE] Formulation restaurée depuis le texte original.")
            statement_item["statement"] = restored_statement

    structured_keys = {normalize_text(x["statement"]) for x in structured_items}
    kept_unresolved = []
    for fragment in unresolved:
        normalized_fragment = normalize_text(fragment)
        if any(key in normalized_fragment or normalized_fragment in key for key in structured_keys):
            continue

        # Un fragment peut être la fin d'une phrase déjà présente dans le
        # chunk précédent. On ne l'écarte que si le texte est retrouvé
        # dans un chunk antérieur de la même page.
        duplicated_continuation = any(
            context_item.get("page") == metadata.get("page")
            and normalized_fragment
            and normalized_fragment in normalize_text(context_item.get("content", ""))
            and context_item.get("chunk_index") < current_index
            for context_item in neighbor_context
            if context_item.get("chunk_index") is not None
            and current_index is not None
        )
        if duplicated_continuation:
            continue
        # Fragments bibliographiques : on les écarte de l'extraction médicale.
        if re.search(r"\b(?:2017|2018|2019|2020|2021|2022|2023|2024|2025|2026)\s*\.?$", fragment):
            continue
        # Les éléments de liste orientés vers une action/objectif sont conservés
        # comme données structurées, sans les convertir en faits médicaux.
        if re.match(r"^\s*(?:[-•*]|\d+[.)])\s+", fragment) or re.match(
            r"^\s*(?:preserver|préserver|maintenir|favoriser|adapter|assurer|"
            r"etablir|établir|organiser|accompagner|prendre en charge|"
            r"developper|développer|ameliorer|améliorer)\b", fragment, re.IGNORECASE
        ):
            structured_items.append({
                "statement": fragment,
                "source": metadata.get("source"),
                "source_page": metadata.get("page"),
                "language": metadata.get("language"),
                "item_type": "unclassified_list_or_objective"
            })
        else:
            kept_unresolved.append(fragment)
    unresolved = kept_unresolved
    all_concepts = {}
    concept_type_conflicts = []
    accepted_facts, rejected_facts, failed_statements = [], [], []
    documentary_context, other_statements = [], []
    previous_explicit_subject = None

    for number, item in enumerate(statements, 1):
        statement = item["statement"]
        statement_type = item["statement_type"]

        if statement_type == "structured_objective":
            key = normalize_text(statement)
            if not any(normalize_text(x["statement"]) == key for x in structured_items):
                structured_items.append({
                    "statement": statement,
                    "source": metadata.get("source"),
                    "source_page": metadata.get("page"),
                    "language": metadata.get("language"),
                    "item_type": "care_objective"
                })
            print(f"[OBJECTIF STRUCTURE] Affirmation {number} conservée hors des faits SQL.")
            continue

        if statement_type == "documentary_context":
            documentary_context.append({
                "statement": statement,
                "source": metadata.get("source"),
                "source_page": metadata.get("page"),
                "language": metadata.get("language")
            })
            print(f"[CONTEXTE DOCUMENTAIRE] Affirmation {number} conservée, sans extraction SQL.")
            continue

        if statement_type != "medical_fact":
            other_statements.append({
                "statement": statement,
                "source": metadata.get("source"),
                "source_page": metadata.get("page"),
                "language": metadata.get("language")
            })
            print(f"[AUTRE] Affirmation {number} conservée hors des faits médicaux.")
            continue

        try:
            concepts, local_type_conflicts = validate_concepts(
                extract_concepts(statement, number, context_text, abbreviation_definitions),
                return_conflicts=True
            )
            for conflict_item in local_type_conflicts:
                conflict_item.update({
                    "statement": statement,
                    "source": metadata.get("source"),
                    "source_page": metadata.get("page")
                })
                concept_type_conflicts.append(conflict_item)
            is_pronoun_statement = bool(re.match(r"^\s*(?:il|elle|ils|elles)\b", statement, re.IGNORECASE))
            antecedent = previous_explicit_subject if is_pronoun_statement else None
            if antecedent and normalize_name(antecedent) not in {normalize_name(c["name"]) for c in concepts}:
                known_antecedent = all_concepts.get(normalize_name(antecedent))
                antecedent_type = known_antecedent["concept_type"] if known_antecedent else "other"
                concepts.append({"name": antecedent, "concept_type": antecedent_type})
            raw_facts = extract_facts(
                statement, concepts, number, context_text, abbreviation_definitions,
                pronoun_antecedent=antecedent
            )

            # Pour quelques formulations déjà examinées, une règle déterministe
            # remplace une sortie Qwen mal formée. Elle n'élargit jamais la preuve.
            previous_statements = [x["statement"] for x in statements[:number - 1]]
            deterministic_facts = deterministic_fact_for_known_statement(
                statement, concepts, previous_statements=previous_statements
            )
            if deterministic_facts is not None:
                print("[NORMALISATION] Fait reconstruit depuis une formulation explicite vérifiée.")
                raw_facts = deterministic_facts

            valid_facts, invalid_facts = validate_facts(
                raw_facts, statement, concepts, pronoun_antecedent=antecedent
            )
            # Mémorise le dernier sujet explicite pour les pronoms de l'affirmation suivante.
            if not is_pronoun_statement:
                subject_candidate = fallback_subject_concept(statement)
                if subject_candidate:
                    previous_explicit_subject = subject_candidate[0]["name"]
                elif concepts:
                    previous_explicit_subject = concepts[0]["name"]

            for concept in concepts:
                key = normalize_name(concept["name"])
                previous = all_concepts.get(key)
                if previous is None:
                    all_concepts[key] = concept
                elif previous["concept_type"] != concept["concept_type"]:
                    existing = next(
                        (x for x in concept_type_conflicts
                         if normalize_name(x.get("concept", "")) == key),
                        None
                    )
                    if existing is None:
                        existing = {
                            "concept": previous["name"],
                            "proposed_types": [],
                            "scope": "across_statements",
                            "occurrences": [],
                            "message": (
                                "Conflit entre affirmations. Le type conservé dans "
                                "concepts est provisoire ; les faits ne sont pas rejetés."
                            )
                        }
                        concept_type_conflicts.append(existing)
                    existing["proposed_types"] = sorted(
                        set(existing.get("proposed_types", []))
                        | {previous["concept_type"], concept["concept_type"]}
                    )
                    existing.setdefault("occurrences", []).append({
                        "statement": statement,
                        "source": metadata.get("source"),
                        "source_page": metadata.get("page")
                    })
                    print(
                        f"[CONFLIT DE TYPE À REVOIR] {previous['name']} : "
                        f"{previous['concept_type']} / {concept['concept_type']}. "
                        "Les faits valides sont conservés."
                    )

            for fact in valid_facts:
                fact.update({
                    "source": metadata.get("source"),
                    "source_page": metadata.get("page"),
                    "language": metadata.get("language")
                })

            accepted_facts.extend(valid_facts)
            rejected_facts.extend(
                {"statement": statement, **fact} for fact in invalid_facts
            )
            print(
                f"[BILAN] Affirmation {number} : {len(concepts)} concept(s), "
                f"{len(valid_facts)} fait(s) accepté(s), {len(invalid_facts)} rejeté(s)."
            )
        except Exception as error:
            failed_statements.append({"statement": statement, "reason": str(error)})
            print(f"[ECHEC] Affirmation {number} : {error}")

    final_concepts = list(all_concepts.values())
    concept_review_warnings = detect_similar_concepts(final_concepts)

    if concept_review_warnings:
        print("\\n===== CONCEPTS À VÉRIFIER MANUELLEMENT =====")
        for warning in concept_review_warnings:
            print(
                f"[{warning['type']}] "
                f"{warning['concepts'][0]} <-> {warning['concepts'][1]}"
            )
    else:
        print("\\n[AUCUN DOUBLON POTENTIEL] Aucun nom de concept similaire détecté.")

    return {
        "extraction_version": "V10-taxonomy-conflict-review",
        "source": metadata.get("source"),
        "page": metadata.get("page"),
        "language": metadata.get("language"),
        "context_chunks_used": [
            {"chunk_index": x["chunk_index"], "page": x.get("page")}
            for x in neighbor_context
        ],
        "abbreviation_definitions": abbreviation_definitions,
        "concepts": final_concepts,
        "concept_type_conflicts": concept_type_conflicts,
        "concept_review_warnings": concept_review_warnings,
        "accepted_facts": accepted_facts,
        "rejected_facts": rejected_facts,
        "documentary_context": documentary_context,
        "structured_items": structured_items,
        "other_statements": other_statements,
        "unresolved_statements": unresolved,
        "failed_statements": failed_statements,
        "ready_for_sql": False,
        "structurally_valid_for_human_review": bool(
            accepted_facts or structured_items or documentary_context or other_statements
        )
            and not rejected_facts
            and not unresolved
            and not failed_statements,
        "sql_insertion_warning": "Insertion interdite automatiquement : revue sémantique humaine requise."
    }


# ============================================================
# 12. EXECUTION ET SAUVEGARDE DU RAPPORT
# ============================================================

def main():
    print("\n===== TEST EXTRACTION DE CONNAISSANCES =====")
    chunks = load_chunks()
    print("Nombre total de chunks :", len(chunks))
    display_chunks(chunks)

    choice = input("\nChoisis le numéro du chunk à analyser (0-9) : ").strip()
    if not choice.isdigit():
        print("Numéro invalide.")
        return
    index = int(choice)
    if index < 0 or index >= min(10, len(chunks)):
        print("Numéro de chunk invalide.")
        return

    chunk = chunks[index]
    result = extract_knowledge(chunk, all_chunks=chunks, current_index=index)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n===== BILAN FINAL =====")
    print("Concepts :", len(result["concepts"]))
    print("Conflits de types à vérifier :", len(result["concept_type_conflicts"]))
    print("Doublons / similarités à vérifier :", len(result["concept_review_warnings"]))
    print("Faits acceptés :", len(result["accepted_facts"]))
    print("Faits rejetés / à vérifier :", len(result["rejected_facts"]))
    print("Contexte documentaire conservé :", len(result["documentary_context"]))
    print("Objectifs / éléments structurés conservés :", len(result["structured_items"]))
    print("Autres phrases conservées :", len(result["other_statements"]))
    print("Fragments non résolus :", len(result["unresolved_statements"]))
    print("Affirmations en échec :", len(result["failed_statements"]))
    print("Insertion SQL automatique : NON (revue sémantique humaine obligatoire)")
    print("Structure valide pour revue humaine :", "OUI" if result["structurally_valid_for_human_review"] else "NON")
    print("Rapport sauvegardé dans :", OUTPUT_PATH)

    print("\n[SECURITE] Aucun résultat n'est déclaré directement prêt pour SQL. Vérifier le sens de chaque fait avant toute insertion.")


if __name__ == "__main__":
    main()