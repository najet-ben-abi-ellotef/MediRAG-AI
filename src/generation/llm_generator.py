
import re
import ollama

from src.generation.context_builder import ContextBuilder
from src.generation.prompt_template import PromptTemplate
from src.retrieval.reranker import Reranker


LLM_MODEL = "qwen3:1.7b"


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

        text = question.lower().strip()

        french_words = {
            "quel", "quelle", "quels", "quelles",
            "comment", "pourquoi", "est", "sont",
            "les", "des", "une", "dans", "avec",
            "peuvent", "maladie", "mémoire", "troubles",
            "premiers", "symptômes", "atteinte"
        }

        english_words = {
            "what", "which", "how", "why",
            "are", "is", "the", "of", "and",
            "can", "does", "do", "early",
            "symptoms", "disease", "memory"
        }

        words = set(re.findall(r"\b\w+\b", text))

        french_score = len(words.intersection(french_words))
        english_score = len(words.intersection(english_words))

        if french_score > english_score:
            return "fr"

        if english_score > french_score:
            return "en"

        try:
            from langdetect import detect

            detected = detect(question)

            if detected in ("fr", "en"):
                return detected

        except Exception:
            pass

        return "en"

    # ========================================================
    # CORRECTION ET FILTRAGE DES CITATIONS
    # ========================================================

    @staticmethod
    def filter_used_sources(answer, sources):

        if not answer or not sources:
            return answer, []

        source_map = {
            str(source["id"]): source
            for source in sources
        }

        # Reconnaître les citations avec ou sans page.
        citation_pattern = re.compile(
            r"\[SOURCE\s+(\d+)"
            r"(?:\s*,\s*page\s+(\d+))?\s*\]",
            flags=re.IGNORECASE
        )

        cited_ids = set()

        def correct_citation(match):

            source_id = match.group(1)
            cited_page = match.group(2)

            source = source_map.get(source_id)

            # Citation inconnue : on la supprime.
            if source is None:
                return ""

            actual_page = str(source["page"])

            # On utilise la page réellement associée
            # au passage sélectionné par ContextBuilder.
            cited_ids.add(source_id)

            return f"[SOURCE {source_id}, page {actual_page}]"

        corrected_answer = citation_pattern.sub(
            correct_citation,
            answer
        )

        used_sources = [
            source
            for source in sources
            if str(source["id"]) in cited_ids
        ]

        return corrected_answer, used_sources

    # ========================================================
    # GENERATION DE LA REPONSE
    # ========================================================

    def generate(self, question, context):

        if not isinstance(question, str) or not question.strip():
            raise ValueError("La question ne peut pas être vide.")

        if not isinstance(context, str) or not context.strip():
            return "Les documents disponibles ne contiennent pas suffisamment d'informations."

        language = self.detect_question_language(question)

        prompt = self.prompt_template.build_prompt(
            question=question,
            context=context,
            language=language
        )

        system_instruction = (
            "You must follow the language, documentary fidelity "
            "and citation instructions in the user prompt."
        )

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

            answer = response["message"]["content"].strip()

            if not answer:
                return "Le modèle n'a pas généré de réponse."

            return answer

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

        # 1. Retrieval + Reranking

        print("\n[1] Recherche et reclassement des passages...")

        results = reranker.search(question)

        if not results:

            return {
                "question": question,
                "answer": "Aucun passage documentaire pertinent n'a été retrouvé.",
                "sources": [],
                "retrieved_count": 0,
                "selected_count": 0
            }

        print("Passages reçus :", len(results))

        # 2. Construction du contexte

        print("\n[2] Construction du contexte...")

        context, sources = self.context_builder.build_context(
            results,
            question=question
        )

        if not context or not context.strip():

            return {
                "question": question,
                "answer": "Les documents disponibles ne contiennent pas suffisamment d'informations.",
                "sources": [],
                "retrieved_count": len(results),
                "selected_count": 0
            }

        print("Passages sélectionnés :", len(sources))
        print("Longueur du contexte :", len(context), "caractères")

        # 3. Génération

        print("\n[3] Génération de la réponse avec Gemma...")

        answer = self.generate(
            question=question,
            context=context
        )

        # 4. Filtrage des sources réellement citées

        print("\n[4] Filtrage des sources réellement citées...")

        answer, used_sources = self.filter_used_sources(
            answer=answer,
            sources=sources
        )

        print("Sources sélectionnées :", len(sources))
        print("Sources réellement citées :", len(used_sources))

        # 5. Résultat final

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

        print("\nSOURCES DOCUMENTAIRES")

        if result["sources"]:

            for source in result["sources"]:

                print(
                    f"[SOURCE {source['id']}] "
                    f"{source['source']} "
                    f"(Page {source['page']}) "
                    f"- {source['language']}"
                )

        else:

            print("Aucune source documentaire pertinente.")

        print("\nSTATISTIQUES")
        print("Passages reçus :", result["retrieved_count"])
        print("Sources citées :", result["selected_count"])

    print("\n===== FIN DU TEST NEUROMIND AI =====")
