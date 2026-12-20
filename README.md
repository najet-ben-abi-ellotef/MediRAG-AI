
# 🧠 NeuroMind AI — Alzheimer & Memory Disorders

## Présentation

NeuroMind AI est un assistant documentaire intelligent basé sur l'architecture RAG (Retrieval-Augmented Generation).

Il permet de poser des questions en français et en anglais sur la maladie d'Alzheimer, les troubles cognitifs et les troubles de la mémoire.

Les réponses sont générées à partir d'un corpus de documents médicaux et accompagnées de références aux sources documentaires.

## Objectifs

- Faciliter la recherche d'informations médicales documentaires.
- Exploiter plusieurs documents PDF.
- Améliorer la pertinence de la recherche sémantique et lexicale.
- Générer des réponses contextualisées et sourcées.
- Limiter les hallucinations du modèle de langage.

## Architecture technique

### 1. Ingestion et prétraitement
- Extraction du texte des PDF avec PyMuPDF.
- OCR avec PaddleOCR pour les contenus nécessitant une reconnaissance optique.
- Nettoyage et segmentation des documents en chunks.
- Détection de la langue française ou anglaise.

### 2. Embeddings et stockage vectoriel
- Sentence Transformers.
- Modèle : `paraphrase-multilingual-MiniLM-L12-v2`.
- ChromaDB pour le stockage des vecteurs.
- Dimension des embeddings : 384.

### 3. Recherche hybride
Le système combine :
- Dense Retrieval : recherche sémantique.
- BM25 : recherche lexicale.
- Reciprocal Rank Fusion (RRF) : fusion des classements.

### 4. Reranking
Un Cross-Encoder réévalue les passages récupérés afin de sélectionner les plus pertinents.

Modèle : `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`.

### 5. Génération des réponses
- Fournisseur LLM : Ollama.
- Modèle : `gemma3:4b`.
- Construction du contexte avec ContextBuilder.
- Prompt strict pour favoriser la fidélité aux documents.
- Citations des sources et des pages.

## Technologies utilisées

| Catégorie | Technologies |
|---|---|
| Langage | Python 3.12 |
| Interface | Streamlit |
| Embeddings | Sentence Transformers |
| Vector Store | ChromaDB |
| Recherche lexicale | BM25 |
| Fusion | RRF |
| Reranking | Cross-Encoder |
| LLM | Ollama / Gemma 3:4b |
| OCR | PaddleOCR |
| Extraction PDF | PyMuPDF |

## Structure du projet

```text
MediRAG-AI/
│
├── app.py
├── main.py
├── README.md
│
├── app/
│   └── streamlit_app.py
│
├── data/
│   └── processed/
│
└── src/
    ├── embeddings/
    ├── evaluation/
    ├── generation/
    ├── ingestion/
    ├── processing/
    ├── retrieval/
    └── vectorstore/
```

## Lancement du projet

### Prérequis
- Python 3.12
- Ollama installé
- Modèle Gemma 3:4b disponible
- Dépendances Python du projet installées

### Télécharger le modèle LLM

```bash
ollama pull gemma3:4b
```

### Lancer Ollama

```bash
ollama serve
```

Si Ollama fonctionne déjà en arrière-plan, cette commande n'est pas nécessaire.

### Lancer l'application

Depuis la racine du projet, avec l'environnement virtuel activé :

```bash
streamlit run app.py
```

L'application est accessible à l'adresse :

`http://localhost:8501`

**Remarque :** les documents PDF originaux et la base vectorielle locale ne sont pas inclus dans ce dépôt. Ils doivent être préparés localement avant une reconstruction complète de l'index.

## Sécurité et limites

NeuroMind AI est un outil de recherche documentaire à vocation pédagogique.

- Il ne réalise aucun diagnostic médical.
- Les réponses dépendent de la qualité et de la couverture du corpus.
- Les informations générées ne remplacent pas une consultation médicale.
- Une réponse peut être incomplète lorsque les documents ne contiennent pas les informations demandées.

## Auteur

Projet académique : **NeuroMind AI — MediRAG AI**

Thématique : Intelligence artificielle, RAG et neurologie.
