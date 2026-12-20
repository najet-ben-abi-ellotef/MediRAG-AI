from pathlib import Path
import re


class ContextBuilder:

    def __init__(
        self,
        max_chunks=5,
        max_per_page=2,
        prefer_question_language=True,
        language_score_tolerance=0.5
    ):

        self.max_chunks = max_chunks
        self.max_per_page = max_per_page
        self.prefer_question_language = prefer_question_language
        self.language_score_tolerance = language_score_tolerance

        print("ContextBuilder initialisé.")
        print("Nombre maximal de passages :", max_chunks)
        print("Passages maximum par page :", max_per_page)
        print("Préférence linguistique :", prefer_question_language)

    # ========================================================
    # DETECTION DE LA LANGUE
    # ========================================================

    @staticmethod
    def detect_question_language(question):

        french_words = {
            "le", "la", "les", "de", "des", "du", "un", "une",
            "quels", "quelles", "est", "sont", "pourquoi",
            "comment", "maladie", "symptômes", "risque",
            "associés", "avec", "dans", "pour", "sur",
            "premiers", "premières", "mémoire", "troubles"
        }

        english_words = {
            "the", "what", "which", "are", "is", "how",
            "why", "when", "where", "early", "symptoms",
            "disease", "memory", "risk", "associated",
            "with", "for", "and", "of", "in"
        }

        words = set(re.findall(r"\b\w+\b", question.lower()))

        french_count = len(words.intersection(french_words))
        english_count = len(words.intersection(english_words))

        if french_count > english_count:
            return "fr"

        if english_count > french_count:
            return "en"

        return "en"

    # ========================================================
    # NORMALISATION DU CONTENU
    # ========================================================

    @staticmethod
    def normalize_content(content):

        content = content.lower()
        content = re.sub(r"\s+", " ", content)

        return content.strip()

    # ========================================================
    # EXTRACTION DU SCORE DE RERANKING
    # ========================================================

    @staticmethod
    def get_rerank_score(chunk):

        score = chunk.get("rerank_score")

        if score is None:
            return float("-inf")

        try:
            return float(score)
        except (TypeError, ValueError):
            return float("-inf")

    # ========================================================
    # SELECTION DES PASSAGES
    # ========================================================

    def select_diverse_results(
        self,
        results,
        question_language=None
    ):

        if not results:
            return []

        # 1. Toujours conserver le classement du Cross-Encoder.
        ranked_results = sorted(
            results,
            key=self.get_rerank_score,
            reverse=True
        )

        # 2. Favoriser la langue de la question uniquement
        # lorsque les scores sont suffisamment proches.
        if (
            self.prefer_question_language
            and question_language
            and ranked_results
        ):

            best_score = self.get_rerank_score(ranked_results[0])

            if best_score != float("-inf"):

                preferred = []
                other = []

                for chunk in ranked_results:

                    score = self.get_rerank_score(chunk)

                    language = (
                        chunk.get("metadata", {})
                        .get("language", "unknown")
                        .lower()
                    )

                    if (
                        language == question_language
                        and best_score - score
                        <= self.language_score_tolerance
                    ):
                        preferred.append(chunk)

                    else:
                        other.append(chunk)

                # On conserve les passages proches du meilleur score,
                # mais on donne la priorité à la langue de la question.
                ranked_results = preferred + other

        # 3. Sélection avec suppression des doublons
        # et limitation des passages par page.

        selected = []
        seen_contents = set()
        page_counts = {}

        for chunk in ranked_results:

            content = chunk.get("content", "").strip()
            metadata = chunk.get("metadata", {})

            if not content:
                continue

            normalized_content = self.normalize_content(content)

            if normalized_content in seen_contents:
                continue

            source = metadata.get(
                "source",
                metadata.get("filename", "Document inconnu")
            )

            page = metadata.get(
                "page",
                metadata.get("page_number", "Inconnue")
            )

            page_key = (str(source), str(page))

            if page_counts.get(page_key, 0) >= self.max_per_page:
                continue

            selected.append(chunk)
            seen_contents.add(normalized_content)

            page_counts[page_key] = (
                page_counts.get(page_key, 0) + 1
            )

            if len(selected) >= self.max_chunks:
                break

        return selected

    # ========================================================
    # CONSTRUCTION DU CONTEXTE
    # ========================================================

    def build_context(self, results, question=""):

        if not results:
            return "", []

        question_language = None

        if question and self.prefer_question_language:

            question_language = self.detect_question_language(
                question
            )

            print("Langue détectée :", question_language)

        selected_results = self.select_diverse_results(
            results,
            question_language
        )

        context_parts = []
        sources = []

        for index, chunk in enumerate(selected_results, start=1):

            metadata = chunk.get("metadata", {})
            content = chunk.get("content", "").strip()

            source = metadata.get(
                "source",
                metadata.get("filename", "Document inconnu")
            )

            source = Path(str(source)).name

            page = metadata.get(
                "page",
                metadata.get("page_number", "Inconnue")
            )

            language = metadata.get("language", "unknown")

            reference = {
                "id": index,
                "source": source,
                "page": page,
                "language": language,
                "rerank_score": chunk.get("rerank_score"),
                "initial_rank": chunk.get("initial_rank"),
                "rerank_rank": chunk.get("rerank_rank")
            }

            sources.append(reference)

            passage = (
                f"[SOURCE {index}]\n"
                f"Document : {source}\n"
                f"Page : {page}\n"
                f"Langue : {language}\n"
                f"Contenu :\n{content}\n"
            )

            context_parts.append(passage)

        context = "\n".join(context_parts)

        return context, sources

    # ========================================================
    # AFFICHAGE DU CONTEXTE
    # ========================================================

    @staticmethod
    def display_context(context, sources):

        print("\n" + "=" * 75)
        print("CONTEXTE CONSTRUIT POUR LE LLM")
        print("=" * 75)

        print(context)

        print("\n" + "=" * 75)
        print("SOURCES SELECTIONNEES")
        print("=" * 75)

        for source in sources:

            print(
                f"[SOURCE {source['id']}] "
                f"{source['source']} "
                f"(Page {source['page']}) "
                f"- Langue : {source['language']} "
                f"- Score : {source['rerank_score']}"
            )

    # ========================================================
    # TEST
    # ========================================================


if __name__ == "__main__":

    from src.retrieval.reranker import Reranker

    print("\n===== TEST DU CONTEXT BUILDER =====")

    reranker = Reranker(
        candidate_k=15,
        top_k=10
    )

    questions = [
        "Quels sont les premiers symptômes de la maladie d'Alzheimer ?",
        "What are the early symptoms of Alzheimer's disease?"
    ]

    builder = ContextBuilder(
        max_chunks=5,
        max_per_page=2,
        prefer_question_language=True,
        language_score_tolerance=0.5
    )

    for question in questions:

        print("\n" + "=" * 75)
        print("QUESTION :", question)
        print("=" * 75)

        results = reranker.search(
            question,
            debug=True
        )

        print("\nPassages reçus :", len(results))

        context, sources = builder.build_context(
            results,
            question=question
        )

        builder.display_context(context, sources)

        print("\nPassages sélectionnés :", len(sources))
        print("Longueur du contexte :", len(context), "caractères")

    print("\n===== TEST TERMINE =====")
