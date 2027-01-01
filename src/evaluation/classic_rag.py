"""Baseline RAG classique documentaire pour NeuroMind AI.

Pipeline : question -> Dense Retrieval ChromaDB -> contexte -> Gemma 3 4B.
Aucun routage agentique, SQL, Web, BM25, Multi-Query ou Cross-Encoder.
Le fichier est indépendant et ne modifie aucun module existant.
"""

from src.retrieval.retriever import Retriever
from src.generation.context_builder import ContextBuilder
from src.generation.llm_generator import LLMGenerator


class ClassicRAG:
    def __init__(self, top_k=15, similarity_threshold=0.30, max_chunks=5):
        print("\n===== INITIALISATION DU RAG CLASSIQUE =====")

        # Recherche sémantique simple dans ChromaDB
        self.retriever = Retriever(
            top_k=top_k,
            similarity_threshold=similarity_threshold
        )

        # Réutilisation du constructeur de contexte et des citations
        self.context_builder = ContextBuilder(
            max_chunks=max_chunks,
            max_per_page=2,
            prefer_question_language=True
        )

        # Même modèle et même prompt que le projet existant
        self.generator = LLMGenerator(model="gemma3:4b")

        print("RAG classique initialisé.")

    def answer_question(self, question):
        if not isinstance(question, str) or not question.strip():
            raise ValueError("La question ne peut pas être vide.")

        question = question.strip()
        print("\n" + "=" * 72)
        print("NEUROMIND AI - RAG CLASSIQUE")
        print("Question :", question)
        print("=" * 72)

        # 1. Recherche Dense uniquement
        print("\n[1/3] Recherche sémantique Dense dans ChromaDB...")
        retrieved = self.retriever.search_relevant(question)
        print("Passages pertinents retrouvés :", len(retrieved))

        if not retrieved:
            return {
                "question": question,
                "answer": "Aucun passage documentaire suffisamment pertinent n'a été retrouvé.",
                "sources": [],
                "retrieved_count": 0,
                "selected_count": 0
            }

        # ContextBuilder attend un score de reranking. Pour le RAG classique,
        # on conserve simplement l'ordre de similarité du Dense Retriever.
        classic_chunks = []
        for chunk in retrieved:
            item = chunk.copy()
            item["rerank_score"] = float(item.get("similarity", 0.0))
            classic_chunks.append(item)

        # 2. Construction du contexte documentaire
        print("\n[2/3] Construction du contexte et des références...")
        context, sources = self.context_builder.build_context(
            classic_chunks,
            question=question
        )

        if not context.strip():
            return {
                "question": question,
                "answer": "Les documents disponibles ne contiennent pas suffisamment d'informations.",
                "sources": [],
                "retrieved_count": len(retrieved),
                "selected_count": 0
            }

        # 3. Génération avec le même LLM et le même prompt que l'Agentic RAG
        print("\n[3/3] Génération de la réponse avec Gemma 3 4B...")
        answer = self.generator.generate(
            question=question,
            context=context
        )

        answer, used_sources = self.generator.filter_used_sources(
            answer=answer,
            sources=sources
        )

        result = {
            "question": question,
            "answer": answer,
            "sources": used_sources,
            "retrieved_count": len(retrieved),
            "selected_count": len(used_sources)
        }

        print("\n===== REPONSE DU RAG CLASSIQUE =====")
        print(answer)
        print("\n===== SOURCES CITEES =====")
        if used_sources:
            for source in used_sources:
                print(
                    f"[SOURCE {source['id']}] {source['source']} "
                    f"(page {source['page']}) - {source['language']}"
                )
        else:
            print("Aucune source citée par le modèle.")

        print("\nPassages récupérés :", result["retrieved_count"])
        print("Sources citées :", result["selected_count"])
        return result


if __name__ == "__main__":
    rag = ClassicRAG(
        top_k=15,
        similarity_threshold=0.30,
        max_chunks=5
    )

    question_test = "Quels sont les facteurs de risque modifiables associés à la démence ?"
    rag.answer_question(question_test)
