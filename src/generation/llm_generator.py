
import re
import ollama

from src.generation.context_builder import ContextBuilder
from src.generation.prompt_template import PromptTemplate
from src.retrieval.reranker import Reranker


# ============================================================
# CONFIGURATION
# ============================================================

LLM_MODEL = "gemma3:4b"


class LLMGenerator:

    def __init__(self, model=LLM_MODEL):

        self.model = model

        print("\n===== INITIALISATION DU LLM GENERATOR =====")
        print("Modèle :", self.model)

        self.client = ollama.Client()

        self.context_builder = ContextBuilder(
            max_chunks=5,
            max_per_page=2
        )

        self.prompt_template = PromptTemplate()

        print("LLM Generator initialisé avec succès.")

    # ========================================================
    # DETECTION DE LA LANGUE
    # ========================================================

    @staticmethod
    def detect_question_language(question):

        """
        Détecter la langue de la question.
        Utilise langdetect avec une solution de secours.
        """

        try:
            from langdetect import detect

            language = detect(question)

            if language == "fr":
                return "fr"

            if language == "en":
                return "en"

        except Exception:
            pass

        # Solution de secours pour les questions courantes
        french_words = {
            "quel", "quelle", "quels", "quelles",
            "comment", "pourquoi", "est", "sont",
            "les", "des", "une", "dans", "avec",
            "peuvent", "maladie", "mémoire", "troubles"
        }

        words = set(re.findall(r"\b\w+\b", question.lower()))

        if words.intersection(french_words):
            return "fr"

        return "en"

    # ========================================================
    # FILTRAGE DES SOURCES CITEES
    # ========================================================

    @staticmethod
    def filter_used_sources(answer, sources):

        """
        Conserver uniquement les sources effectivement citées
        dans la réponse du LLM.
        """

        cited_ids = {
            int(source_id)
            for source_id in re.findall(
                r"\[SOURCE\s+(\d+)\s*,\s*page\s+\d+\]",
                answer,
                flags=re.IGNORECASE
            )
        }

        if not cited_ids:
            return []

        return [
            source
            for source in sources
            if source.get("id") in cited_ids
        ]

    # ========================================================
    # GENERATION DE LA REPONSE
    # ========================================================

    def generate(self, question, context):

        if not isinstance(question, str) or not question.strip():
            raise ValueError("La question ne peut pas être vide.")

        if not isinstance(context, str) or not context.strip():
            return (
                "Les documents disponibles ne contiennent pas "
                "suffisamment d'informations pour répondre."
            )

        language = self.detect_question_language(question)

        if language == "fr":
            language_instruction = (
                "La question est en FRANÇAIS. "
                "Tu dois répondre entièrement en FRANÇAIS."
            )
        else:
            language_instruction = (
                "The question is in ENGLISH. "
                "You MUST answer entirely in ENGLISH. "
                "Do not write any French sentences."
            )

        prompt = self.prompt_template.build_prompt(
            question=question,
            context=context
        )

        system_instruction = f"""
Tu es NeuroMind AI, un assistant documentaire médical.

INSTRUCTION PRIORITAIRE SUR LA LANGUE :
{language_instruction}

Respecte obligatoirement la langue de la question.

Tu dois :
- Utiliser uniquement les informations pertinentes du contexte.
- Ne jamais inventer une information médicale.
- Ne jamais inventer une citation ou une page.
- Ne pas utiliser un passage hors sujet.
- Si les documents ne permettent pas de répondre,
  le dire clairement.
- Ne pas ajouter des informations générales pour remplir
  artificiellement la réponse.
"""

        print("\nEnvoi du prompt à Ollama...")
        print("Modèle :", self.model)
        print("Langue détectée :", language)
        print("Longueur du prompt :", len(prompt), "caractères")

        try:

            response = self.client.chat(
                model=self.model,
                messages=[
                    {
                        "role": "system",
                        "content": system_instruction
                    },
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],
                options={
                    "temperature": 0.1
                }
            )

            answer = response["message"]["content"]

            if not answer or not answer.strip():

                return (
                    "Le modèle n'a pas généré de réponse. "
                    "Veuillez réessayer."
                )

            return answer.strip()

        except Exception as error:

            print("\nERREUR OLLAMA :", str(error))

            return (
                "Une erreur est survenue pendant la génération "
                "de la réponse avec Ollama."
            )

    # ========================================================
    # PIPELINE RAG COMPLET
    # ========================================================

    def answer_question(self, question, reranker):

        if not isinstance(question, str) or not question.strip():
            raise ValueError("La question ne peut pas être vide.")

        print("\n" + "=" * 75)
        print("NEUROMIND AI - PIPELINE RAG COMPLET")
        print("=" * 75)

        print("\nQuestion :", question)

        # ----------------------------------------------------
        # 1. RETRIEVAL + RERANKING
        # ----------------------------------------------------

        print("\n[1] Recherche et reclassement des passages...")

        results = reranker.search(question)

        if not results:

            print("Aucun passage retrouvé.")

            return {
                "question": question,
                "answer": (
                    "Aucun passage documentaire pertinent "
                    "n'a été retrouvé."
                ),
                "sources": [],
                "retrieved_count": 0,
                "selected_count": 0
            }

        print("Passages reçus du Reranker :", len(results))

        # ----------------------------------------------------
        # 2. CONSTRUCTION DU CONTEXTE
        # ----------------------------------------------------

        print("\n[2] Sélection et construction du contexte...")

        context, sources = self.context_builder.build_context(
            results,
            question=question
        )

        if not context or not context.strip():

            print("Le contexte construit est vide.")

            return {
                "question": question,
                "answer": (
                    "Les documents disponibles ne contiennent pas "
                    "suffisamment d'informations pour répondre."
                ),
                "sources": [],
                "retrieved_count": len(results),
                "selected_count": 0
            }

        print("Passages sélectionnés :", len(sources))
        print("Longueur du contexte :", len(context), "caractères")

        # ----------------------------------------------------
        # 3. GENERATION AVEC GEMMA
        # ----------------------------------------------------

        print("\n[3] Génération de la réponse avec Gemma...")

        answer = self.generate(
            question=question,
            context=context
        )

        # ----------------------------------------------------
        # 4. FILTRAGE DES SOURCES
        # ----------------------------------------------------

        print("\n[4] Filtrage des sources réellement citées...")

        used_sources = self.filter_used_sources(
            answer=answer,
            sources=sources
        )

        print("Sources sélectionnées :", len(sources))
        print("Sources citées :", len(used_sources))

        # ----------------------------------------------------
        # 5. RESULTAT FINAL
        # ----------------------------------------------------

        print("\n[5] Pipeline terminé.")

        return {
            "question": question,
            "answer": answer,
            "sources": used_sources,
            "retrieved_count": len(results),
            "selected_count": len(used_sources)
        }


# ============================================================
# TEST DU PIPELINE RAG COMPLET
# ============================================================

if __name__ == "__main__":

    print("\n===== TEST NEUROMIND AI =====")

    reranker = Reranker(
        candidate_k=15,
        top_k=10
    )

    generator = LLMGenerator()

    questions = [
        "Quels sont les premiers symptômes de la maladie d'Alzheimer ?",
        "What are the early symptoms of Alzheimer's disease?",
        "Quelle est la capitale du Japon ?"
    ]

    for question in questions:

        result = generator.answer_question(
            question=question,
            reranker=reranker
        )

        print("\n" + "=" * 75)
        print("REPONSE FINALE")
        print("=" * 75)

        print(result["answer"])

        print("\nSOURCES REELLEMENT CITEES")

        if result["sources"]:

            for source in result["sources"]:

                print(
                    f"[SOURCE {source['id']}] "
                    f"{source['source']} "
                    f"(Page {source['page']}) "
                    f"- {source['language']}"
                )

        else:

            print("Aucune source documentaire citée.")

        print("\nSTATISTIQUES")
        print("Passages reçus :", result["retrieved_count"])
        print("Sources citées :", result["selected_count"])

    print("\n===== FIN DU TEST NEUROMIND AI =====")
