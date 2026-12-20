
import streamlit as st

from src.generation.llm_generator import LLMGenerator
from src.retrieval.reranker import Reranker


st.set_page_config(
    page_title="NeuroMind AI",
    page_icon="🧠",
    layout="wide"
)


@st.cache_resource
def initialize_pipeline():
    reranker = Reranker(candidate_k=15, top_k=10)
    generator = LLMGenerator()
    return reranker, generator


st.title("🧠 NeuroMind AI")
st.subheader("Assistant documentaire — Alzheimer et troubles de la mémoire")

st.markdown(
    "Posez vos questions en français ou en anglais. "
    "Les réponses sont générées à partir des documents intégrés au corpus."
)

try:
    with st.spinner("Initialisation du système RAG..."):
        reranker, generator = initialize_pipeline()

    st.success("Système RAG prêt.")

except Exception as error:
    st.error(f"Erreur lors de l'initialisation : {error}")
    st.stop()


if "messages" not in st.session_state:
    st.session_state.messages = []


with st.sidebar:
    st.header("NeuroMind AI")
    st.write("Recherche documentaire bilingue FR / EN")
    st.divider()

    if st.button("Effacer la conversation"):
        st.session_state.messages = []
        st.rerun()

    st.caption("Modèle : Gemma 3:4b")
    st.caption("Fournisseur : Ollama")
    st.caption("Retrieval : Dense + BM25 + RRF")
    st.caption("Reranking : Cross-Encoder")


for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

        if message["role"] == "assistant" and message.get("sources"):
            with st.expander("Sources documentaires"):
                for index, source in enumerate(message["sources"], 1):
                    st.markdown(
                        f"**Source {index}** — "
                        f"{source.get('source', 'Document inconnu')} "
                        f"(page {source.get('page', '?')})"
                    )


question = st.chat_input("Posez votre question sur Alzheimer...")


if question:
    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Recherche des passages et génération de la réponse..."):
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

                st.markdown(answer)

                if sources:
                    with st.expander("Sources documentaires", expanded=True):
                        for index, source in enumerate(sources, 1):
                            st.markdown(
                                f"**Source {index}** — "
                                f"{source.get('source', 'Document inconnu')} "
                                f"(page {source.get('page', '?')})"
                            )

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "sources": sources
                })

            except Exception as error:
                st.error(f"Erreur pendant la génération : {error}")
