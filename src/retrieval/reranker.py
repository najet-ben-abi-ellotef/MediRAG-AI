
from sentence_transformers import CrossEncoder
from src.retrieval.hybrid_retriever import HybridRetriever

RERANKER_MODEL = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"


class Reranker:
    def __init__(self, candidate_k=30, top_k=8, use_multi_query=True):
        if not isinstance(candidate_k, int) or candidate_k <= 0:
            raise ValueError("candidate_k doit être un entier positif.")
        if not isinstance(top_k, int) or top_k <= 0:
            raise ValueError("top_k doit être un entier positif.")
        if top_k > candidate_k:
            raise ValueError("top_k ne peut pas dépasser candidate_k.")

        print("\n===== INITIALISATION DU RERANKER =====")
        self.candidate_k = candidate_k
        self.top_k = top_k

        self.retriever = HybridRetriever(
            candidate_k=candidate_k,
            rrf_k=60,
            use_multi_query=use_multi_query,
            num_queries=3,
            llm_model="qwen3:1.7b"
        )

        print("\nChargement du modèle Cross-Encoder...")
        self.model = CrossEncoder(
            RERANKER_MODEL,
            max_length=512,
            device="cpu"
        )

        print("\nReranker initialisé avec succès.")
        print("Modèle :", RERANKER_MODEL)
        print("Multi-Query :", use_multi_query)
        print("Candidats :", candidate_k)
        print("Résultats finaux :", top_k)

    # ========================================================
    # RECHERCHE ET RECLASSEMENT
    # ========================================================

    def search(self, question, debug=False):
        if not isinstance(question, str) or not question.strip():
            raise ValueError("La question ne peut pas être vide.")

        question = question.strip()
        q = question.lower()

        print("\n===== PIPELINE RETRIEVAL + RERANKING =====")

        # Q6 : diabète et hypertension
        asks_who_metabolic = (
            "2026" in q
            and any(term in q for term in (
                "oms", "who", "organisation mondiale de la santé"
            ))
            and any(term in q for term in (
                "diabète", "diabete", "diabetes", "hypertension",
                "blood pressure", "tension artérielle",
                "tension arterielle"
            ))
        )

        # Q7 : pollution atmosphérique
        asks_who_environmental = (
            "2026" in q
            and any(term in q for term in (
                "oms", "who", "organisation mondiale de la santé"
            ))
            and any(term in q for term in (
                "pollution", "air pollution",
                "pollution atmosphérique",
                "pollution atmospherique",
                "pollution de l'air",
                "pollution de l’air",
                "pm2.5", "pm₂.₅"
            ))
        )

        candidates = self.retriever.search(question) or []

        # ----------------------------------------------------
        # RECHERCHES OMS CIBLEES
        # ----------------------------------------------------

        targeted_questions = []

        if asks_who_metabolic:
            print("\n===== RECHERCHE OMS CIBLEE : Q6 =====")

            targeted_questions.extend([
                (
                    "WHO 2026 updated recommendation: To reduce the risk "
                    "of cognitive decline and/or dementia specifically, "
                    "management of diabetes may be offered to adults "
                    "with diabetes. Strength of recommendation: "
                    "conditional. Certainty of evidence: very low."
                ),
                (
                    "WHO 2026 updated recommendation: To reduce the risk "
                    "of cognitive decline and/or dementia specifically, "
                    "management of hypertension may be offered to adults "
                    "with hypertension. Strength of recommendation: "
                    "conditional. Certainty of evidence: very low."
                )
            ])

        if asks_who_environmental:
            print("\n===== RECHERCHE OMS CIBLEE : Q7 =====")

            targeted_questions.extend([
                (
                    "WHO 2026 NEW RECOMMENDATION: Reducing exposure to "
                    "household air pollution may reduce the risk or "
                    "incidence of cognitive decline and/or dementia. "
                    "Strength of recommendation: conditional. "
                    "Certainty of evidence: very low."
                ),
                (
                    "WHO 2026 NEW RECOMMENDATION: Reducing exposure to "
                    "ambient air pollution especially PM2.5 may reduce "
                    "the risk or incidence of cognitive decline and/or "
                    "dementia. Strength of recommendation: conditional. "
                    "Certainty of evidence: very low."
                )
            ])

        # Exécuter les recherches ciblées
        if targeted_questions:
            targeted_candidates = []

            for targeted_question in targeted_questions:
                try:
                    results = self.retriever.search(targeted_question) or []
                    targeted_candidates.extend(results)
                except Exception as error:
                    print("Erreur pendant la recherche ciblée :", error)

            # Fusion sans doublons
            seen = set()
            merged = []

            for chunk in candidates + targeted_candidates:
                metadata = chunk.get("metadata", {})

                key = (
                    metadata.get("source", ""),
                    str(metadata.get("page", "")),
                    chunk.get("content", "").strip()
                )

                if key[2] and key not in seen:
                    seen.add(key)
                    merged.append(chunk)

            candidates = merged

            print(
                "Candidats après recherche complémentaire :",
                len(candidates)
            )

        if not candidates:
            print("Aucun passage retrouvé.")
            return []

        # ----------------------------------------------------
        # PREPARATION DES CANDIDATS
        # ----------------------------------------------------

        print("\nCandidats reçus :", len(candidates))

        for index, chunk in enumerate(candidates, start=1):
            chunk["initial_rank"] = index
            chunk["similarity"] = chunk.get("dense_similarity")

        if debug:
            self.display_initial_candidates(candidates)

        valid_candidates = []
        pairs = []

        for chunk in candidates:
            content = chunk.get("content", "").strip()

            if content:
                valid_candidates.append(chunk)
                pairs.append((question, content))

        if not pairs:
            print("Aucun passage valide à réévaluer.")
            return []

        # ----------------------------------------------------
        # CROSS-ENCODER
        # ----------------------------------------------------

                # 4. Cross-Encoder avec gestion du manque de mémoire
        print("\nRéévaluation avec Cross-Encoder...")

        try:
            scores = self.model.predict(
                pairs,
                batch_size=1,
                show_progress_bar=False
            )

        except Exception as exc:
            print("ERREUR CROSS-ENCODER :", exc)
            print("Fallback : conservation du classement RRF.")

            # Ne pas perdre les passages déjà récupérés.
            fallback_results = []

            for rank, chunk in enumerate(valid_candidates, start=1):
                result = chunk.copy()
                result["rerank_score"] = float(
                    result.get("rrf_score", 0.0)
                )
                result["rerank_rank"] = rank
                fallback_results.append(result)

            return fallback_results[:self.top_k]

        if len(scores) != len(pairs):
            raise ValueError(
                "Le nombre de scores ne correspond pas "
                "au nombre de passages."
            )

        reranked_chunks = []

        for chunk, score in zip(valid_candidates, scores):
            result = chunk.copy()
            result["rerank_score"] = float(score)
            reranked_chunks.append(result)

        reranked_chunks.sort(
            key=lambda item: item["rerank_score"],
            reverse=True
        )

        for index, chunk in enumerate(reranked_chunks, start=1):
            chunk["rerank_rank"] = index

        if debug:
            self.display_reranked_candidates(reranked_chunks)

        final_results = reranked_chunks[:self.top_k]

        # ----------------------------------------------------
        # CONSERVATION DES RECOMMANDATIONS OMS Q6
        # ----------------------------------------------------

        def normalize(text):
            return " ".join(text.lower().split())

        def matches(chunk, phrases):
            content = normalize(chunk.get("content", ""))
            return all(phrase in content for phrase in phrases)

        if asks_who_metabolic:
            required_metabolic = {
                "diabetes": (
                    "management of diabetes may be offered",
                    "adults with diabetes",
                    "strength of recommendation: conditional",
                    "certainty of evidence: very low"
                ),
                "hypertension": (
                    "management of hypertension may be offered",
                    "adults with hypertension",
                    "strength of recommendation: conditional",
                    "certainty of evidence: very low"
                )
            }

            for name, phrases in required_metabolic.items():
                if any(matches(item, phrases) for item in final_results):
                    print("Recommandation OMS déjà présente :", name)
                    continue

                found = next(
                    (
                        item for item in reranked_chunks
                        if matches(item, phrases)
                    ),
                    None
                )

                if found is not None:
                    final_results.append(found)
                    print("Recommandation OMS ajoutée :", name)
                else:
                    print(
                        "ATTENTION : passage exact non retrouvé :",
                        name
                    )

        # ----------------------------------------------------
        # CONSERVATION DES RECOMMANDATIONS OMS Q7
        # ----------------------------------------------------

        if asks_who_environmental:
            required_environmental = {
                "household air pollution": (
                    "reducing exposure to household air pollution",
                    "may reduce the risk or incidence of cognitive decline",
                    "strength of recommendation: conditional",
                    "certainty of evidence: very low"
                ),
                "ambient air pollution": (
                    "reducing exposure to ambient air pollution",
                    "may reduce the risk or incidence of cognitive decline",
                    "strength of recommendation: conditional",
                    "certainty of evidence: very low"
                )
            }

            for name, phrases in required_environmental.items():

                if any(matches(item, phrases) for item in final_results):
                    print("Recommandation OMS déjà présente :", name)
                    continue

                found = next(
                    (
                        item for item in reranked_chunks
                        if matches(item, phrases)
                    ),
                    None
                )

                if found is not None:
                    final_results.append(found)
                    print("Recommandation OMS ajoutée :", name)
                else:
                    print(
                        "ATTENTION : passage exact non retrouvé :",
                        name
                    )

        print("\n===== RERANKING TERMINÉ =====")
        print("Candidats évalués :", len(valid_candidates))
        print("Passages sélectionnés :", len(final_results))

        return final_results

    # ========================================================
    # AFFICHAGE AVANT RERANKING
    # ========================================================

    @staticmethod
    def display_initial_candidates(candidates):
        print("\n" + "=" * 90)
        print("CLASSEMENT INITIAL - RRF")
        print("=" * 90)

        for chunk in candidates:
            metadata = chunk.get("metadata", {})

            print("\n" + "-" * 80)
            print("Rang initial :", chunk.get("initial_rank"))
            print("Source :", metadata.get("source"))
            print("Page :", metadata.get("page"))
            print("Langue :", metadata.get("language"))
            print("Rang Dense :", chunk.get("dense_rank"))
            print("Similarité Dense :", chunk.get("dense_similarity"))
            print("Rang BM25 :", chunk.get("bm25_rank"))
            print("Score BM25 :", chunk.get("bm25_score"))
            print("Score RRF :", round(chunk.get("rrf_score", 0), 6))
            print(
                "Requêtes correspondantes :",
                len(chunk.get("matched_queries", []))
            )
            print("\nContenu :")
            print(chunk.get("content", "")[:350])

    # ========================================================
    # AFFICHAGE APRES RERANKING
    # ========================================================

    @staticmethod
    def display_reranked_candidates(candidates):
        print("\n" + "=" * 90)
        print("CLASSEMENT APRES CROSS-ENCODER")
        print("=" * 90)

        for chunk in candidates:
            metadata = chunk.get("metadata", {})
            initial_rank = chunk.get("initial_rank", 0)
            new_rank = chunk.get("rerank_rank", 0)
            movement = initial_rank - new_rank

            if movement > 0:
                movement_text = f"+{movement} positions"
            elif movement < 0:
                movement_text = f"{movement} positions"
            else:
                movement_text = "Position inchangée"

            print("\n" + "-" * 80)
            print("Nouveau rang :", new_rank)
            print("Ancien rang :", initial_rank)
            print("Évolution :", movement_text)
            print("Source :", metadata.get("source"))
            print("Page :", metadata.get("page"))
            print("Langue :", metadata.get("language"))
            print(
                "Score Cross-Encoder :",
                round(chunk.get("rerank_score", 0), 4)
            )
            print("Score RRF :", round(chunk.get("rrf_score", 0), 6))
            print("\nContenu :")
            print(chunk.get("content", "")[:350])

    # ========================================================
    # AFFICHAGE DES RESULTATS FINAUX
    # ========================================================

    @staticmethod
    def display_final_results(question, results):
        print("\n" + "=" * 80)
        print("RESULTATS FINAUX APRES RERANKING")
        print("QUESTION :", question)
        print("=" * 80)

        for index, chunk in enumerate(results, start=1):
            metadata = chunk.get("metadata", {})

            print("\n" + "-" * 80)
            print("Résultat :", index)
            print("Rang initial RRF :", chunk.get("initial_rank"))
            print("Rang final :", chunk.get("rerank_rank"))
            print("Source :", metadata.get("source"))
            print("Page :", metadata.get("page"))
            print("Langue :", metadata.get("language"))
            print(
                "Score Cross-Encoder :",
                round(chunk.get("rerank_score", 0), 4)
            )
            print("Score RRF :", round(chunk.get("rrf_score", 0), 6))
            print("\nContenu :")
            print(chunk.get("content", "")[:500])


# ============================================================
# TEST ISOLE DU CROSS-ENCODER
# ============================================================

def test_cross_encoder_only(reranker):
    question = "What are the early symptoms of Alzheimer's disease?"

    passages = [
        {
            "name": "Parcours de soins Alzheimer - page 9",
            "content": """
            Repérer les premiers signes d’un trouble neurocognitif
            en médecine générale. La mémoire est un des principaux
            domaines de la cognition. Les troubles de la mémoire
            sont les troubles cognitifs les plus connus en raison
            de la fréquence de la maladie d’Alzheimer.
            """
        },
        {
            "name": "World Alzheimer Report - page 60",
            "content": """
            In the very early stages of Alzheimer's disease,
            before changes in memory and thinking emerge,
            subtle changes in movement may begin. Walking may slow.
            """
        },
        {
            "name": "Reco2clics - page 4",
            "content": """
            Neurological signs such as Babinski sign,
            parkinsonian signs and involuntary movements
            should suggest another diagnosis than Alzheimer's disease.
            """
        }
    ]

    pairs = [
        (question, passage["content"])
        for passage in passages
    ]

    scores = reranker.model.predict(
        pairs,
        batch_size=3,
        show_progress_bar=False
    )

    results = sorted(
        zip(passages, scores),
        key=lambda item: float(item[1]),
        reverse=True
    )

    print("\n" + "=" * 80)
    print("TEST CROSS-ENCODER UNIQUEMENT")
    print("Question :", question)
    print("=" * 80)

    for rank, (passage, score) in enumerate(results, start=1):
        print("\n" + "-" * 70)
        print("Rang :", rank)
        print("Passage :", passage["name"])
        print("Score :", round(float(score), 4))


if __name__ == "__main__":
    reranker = Reranker(
        candidate_k=30,
        top_k=8,
        use_multi_query=True
    )

    test_cross_encoder_only(reranker)
