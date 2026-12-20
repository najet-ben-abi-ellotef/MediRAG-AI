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

        # Client Ollama
        self.client = ollama.Client()

        # Construction du contexte
        self.context_builder = ContextBuilder(
            max_chunks=5,
            max_per_page=2
        )

        # Instructions envoyées au LLM
        self.prompt_template = PromptTemplate()

        print("LLM Generator initialisé avec succès.")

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

        # Construction du prompt
        prompt = self.prompt_template.build_prompt(
            question=question,
            context=context
        )

        print("\nEnvoi du prompt à Ollama...")
        print("Modèle :", self.model)
        print("Longueur du prompt :", len(prompt), "caractères")

        try:

            response = self.client.chat(
                model=self.model,
                messages=[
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

        except Exception as e:

            print("\nERREUR OLLAMA :", str(e))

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

        # IMPORTANT :
        # On transmet également la question afin que le
        # ContextBuilder puisse tenir compte de sa langue.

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
        # 4. RESULTAT FINAL
        # ----------------------------------------------------

        print("\n[4] Pipeline terminé.")

        return {
            "question": question,
            "answer": answer,
            "sources": sources,
            "retrieved_count": len(results),
            "selected_count": len(sources)
        }


# ============================================================
# TEST DU PIPELINE RAG COMPLET
# ============================================================

if __name__ == "__main__":

    print("\n===== TEST NEUROMIND AI =====")

    # --------------------------------------------------------
    # 1. INITIALISATION DU RERANKER
    # --------------------------------------------------------

    reranker = Reranker(
        candidate_k=15,
        top_k=10
    )

    # --------------------------------------------------------
    # 2. INITIALISATION DU GENERATEUR
    # --------------------------------------------------------

    generator = LLMGenerator()

    # --------------------------------------------------------
    # 3. QUESTIONS DE TEST FRANCAIS / ANGLAIS
    # --------------------------------------------------------

    questions = [
        "Quels sont les premiers symptômes de la maladie d'Alzheimer ?",
        "What are the early symptoms of Alzheimer's disease?"
    ]

    # --------------------------------------------------------
    # 4. EXECUTION DU PIPELINE
    # --------------------------------------------------------

    for question in questions:

        result = generator.answer_question(
            question=question,
            reranker=reranker
        )

        print("\n" + "=" * 75)
        print("REPONSE FINALE")
        print("=" * 75)

        print(result["answer"])

        # ----------------------------------------------------
        # SOURCES
        # ----------------------------------------------------

        print("\nSOURCES DU CONTEXTE")

        if result["sources"]:

            for source in result["sources"]:

                print(
                    f"[SOURCE {source['id']}] "
                    f"{source['source']} "
                    f"(Page {source['page']}) "
                    f"- {source['language']}"
                )

        else:

            print("Aucune source disponible.")

        # ----------------------------------------------------
        # STATISTIQUES
        # ----------------------------------------------------

        print("\nSTATISTIQUES")

        print(
            "Passages reçus :",
            result["retrieved_count"]
        )

        print(
            "Passages sélectionnés :",
            result["selected_count"]
        )

    print("\n===== FIN DU TEST NEUROMIND AI =====")
