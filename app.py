
import streamlit as st

from src.agent.graph import ask_agent


# ============================================================
# CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="NeuroMind AI",
    page_icon="🧠",
    layout="wide"
)


# ============================================================
# INTERFACE
# ============================================================

st.title("🧠 NeuroMind AI")

st.subheader(
    "Assistant Agentic RAG — Alzheimer et troubles de la mémoire"
)

st.markdown(
    "Posez vos questions en français ou en anglais. "
    "NeuroMind AI utilise un agent intelligent pour rechercher "
    "des informations dans les documents médicaux et la base SQL."
)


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

    st.write("Assistant documentaire bilingue FR / EN")

    st.divider()

    if st.button(
        "Effacer la conversation",
        use_container_width=True
    ):
        st.session_state.messages = []
        st.rerun()

    st.divider()

    st.markdown("### Configuration")

    st.caption("Agent : LangGraph")
    st.caption("LLM : Qwen 2.5:3b")
    st.caption("Fournisseur : Ollama")
    st.caption("Documents : Hybrid Retrieval")
    st.caption("Recherche : Dense + BM25 + RRF")
    st.caption("Reranking : Cross-Encoder")
    st.caption("Base de données : SQLite")

    st.divider()

    st.markdown("### Corpus documentaire")

    st.caption("5 documents PDF")
    st.caption("1 357 chunks indexés")
    st.caption("Français / Anglais")


# ============================================================
# AFFICHAGE DE L'HISTORIQUE
# ============================================================

for message in st.session_state.messages:

    with st.chat_message(message["role"]):
        st.markdown(message["content"])


# ============================================================
# QUESTION UTILISATEUR
# ============================================================

question = st.chat_input(
    "Posez votre question sur Alzheimer..."
)


if question:

    # Afficher la question
    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):
        st.markdown(question)

    # Exécuter l'agent LangGraph
    with st.chat_message("assistant"):

        with st.spinner(
            "NeuroMind AI analyse votre question et recherche les informations..."
        ):

            try:

                answer = ask_agent(question)

                if not answer or not str(answer).strip():
                    answer = (
                        "L'agent n'a pas généré de réponse exploitable."
                    )

                st.markdown(answer)

                # Sauvegarder la réponse
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": str(answer)
                })

            except Exception as error:

                st.error(
                    f"Erreur pendant l'exécution de l'agent : {error}"
                )
