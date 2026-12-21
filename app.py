
import streamlit as st

from src.generation.llm_generator import LLMGenerator
from src.retrieval.reranker import Reranker


# ============================================================
# CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="NeuroMind AI",
    page_icon="🧠",
    layout="wide"
)


# ============================================================
# INITIALISATION DU PIPELINE
# ============================================================

@st.cache_resource
def initialize_pipeline():

    reranker = Reranker(
        candidate_k=15,
        top_k=10
    )

    generator = LLMGenerator()

    return reranker, generator


# ============================================================
# INTERFACE PRINCIPALE
# ============================================================

st.title("🧠 NeuroMind AI")

st.subheader(
    "Assistant documentaire — Alzheimer et troubles de la mémoire"
)

st.markdown(
    "Posez vos questions en français ou en anglais. "
    "Les réponses sont générées à partir des documents "
    "médicaux intégrés au corpus."
)


# ============================================================
# INITIALISATION
# ============================================================

try:

    with st.spinner("Initialisation du système RAG..."):

        reranker, generator = initialize_pipeline()

    st.success("Système RAG prêt.")

except Exception as error:

    st.error(f"Erreur lors de l'initialisation : {error}")
    st.stop()


# ============================================================
# SESSION STATE
# ============================================================

if "messages" not in st.session_state:
    st.session_state.messages = []


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:

    st.header("🧠 NeuroMind AI")

    st.write("Recherche documentaire bilingue FR / EN")

    st.divider()

    if st.button("Effacer la conversation", use_container_width=True):

        st.session_state.messages = []
        st.rerun()

    st.divider()

    st.markdown("### Configuration")

    st.caption("LLM : Gemma 3:4b")
    st.caption("Fournisseur : Ollama")
    st.caption("Embeddings : Multilingual MiniLM")
    st.caption("Vector Store : ChromaDB")
    st.caption("Retrieval : Dense + BM25 + RRF")
    st.caption("Reranking : Cross-Encoder")

    st.divider()

    st.markdown("### Corpus documentaire")

    st.caption("5 documents PDF")
    st.caption("1 357 chunks indexés")
    st.caption("Français / Anglais")


# ============================================================
# AFFICHAGE DES SOURCES DOCUMENTAIRES
# ============================================================

def display_sources(sources):

    if not sources:
        st.info("Aucune source documentaire pertinente.")
        return

    with st.expander(
        "📚 Sources documentaires",
        expanded=True
    ):

        for source in sources:

            source_id = source.get("id", "?")
            filename = source.get("source", "Document inconnu")
            page = source.get("page", "?")
            language = source.get("language", "Non précisée")

            language_label = {
                "fr": "Français",
                "en": "English"
            }.get(language, language)

            st.markdown(
                f"""
                **SOURCE {source_id}**

                📄 `{filename}`

                - Page : {page}
                - Langue : {language_label}
                """
            )

            st.divider()


# ============================================================
# AFFICHAGE DE L'HISTORIQUE
# ============================================================

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

        if (
            message["role"] == "assistant"
            and message.get("sources")
        ):

            display_sources(message["sources"])


# ============================================================
# QUESTION UTILISATEUR
# ============================================================

question = st.chat_input(
    "Posez votre question sur Alzheimer..."
)


if question:

    # Afficher et enregistrer la question

    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):

        st.markdown(question)

    # Génération de la réponse

    with st.chat_message("assistant"):

        with st.spinner(
            "Recherche des passages et génération de la réponse..."
        ):

            try:

                result = generator.answer_question(
                    question=question,
                    reranker=reranker
                )

                answer = result.get(
                    "answer",
                    "Aucune réponse n'a été générée."
                )

                sources = result.get("sources", [])

                # Afficher la réponse

                st.markdown(answer)

                # Afficher les sources documentaires

                display_sources(sources)

                # Afficher les statistiques

                with st.expander("Statistiques du RAG"):

                    st.metric(
                        "Passages récupérés",
                        result.get("retrieved_count", 0)
                    )

                    st.metric(
                        "Sources utilisées",
                        len(sources)
                    )

                # Sauvegarder dans l'historique

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "sources": sources
                })

            except Exception as error:

                st.error(
                    f"Erreur pendant la génération : {error}"
                )
