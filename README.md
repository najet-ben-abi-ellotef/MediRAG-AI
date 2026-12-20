# 🧠 NeuroMind AI — Alzheimer & Memory Disorders

## 1. Présentation

**NeuroMind AI** est un assistant documentaire intelligent basé sur l'architecture **RAG (Retrieval-Augmented Generation)**.

Il permet de poser des questions en français et en anglais sur la maladie d'Alzheimer, les troubles cognitifs et les troubles de la mémoire.

Les réponses sont générées à partir d'un corpus de documents médicaux et accompagnées de références aux sources documentaires utilisées.

Le projet vise à améliorer l'accès à l'information documentaire grâce à la recherche hybride et aux modèles de langage.

## 2. Objectifs

- Faciliter la recherche d'informations médicales documentaires.
- Exploiter plusieurs documents PDF en français et en anglais.
- Combiner la recherche sémantique et lexicale.
- Générer des réponses contextualisées et sourcées.
- Réduire les hallucinations grâce à un prompt strict et au contexte documentaire.
- Signaler les informations absentes ou insuffisantes dans le corpus.

## 3. Architecture technique

### 3.1. Ingestion et prétraitement

- Extraction du texte des PDF avec PyMuPDF.
- OCR avec PaddleOCR pour les pages contenant du contenu sous forme d'image.
- Nettoyage du texte et suppression des éléments répétitifs.
- Segmentation des documents en chunks avec chevauchement.
- Détection de la langue française ou anglaise.
- Conservation des métadonnées : document source, numéro de page et index du chunk.

### 3.2. Embeddings et stockage vectoriel

- Bibliothèque : Sentence Transformers.
- Modèle : `paraphrase-multilingual-MiniLM-L12-v2`.
- Base vectorielle : ChromaDB.
- Dimension des embeddings : 384.
- Distance utilisée : Cosine Similarity.

### 3.3. Recherche hybride

Le système combine deux méthodes de recherche :

- **Dense Retrieval** : recherche sémantique basée sur les embeddings.
- **Sparse Retrieval (BM25)** : recherche lexicale basée sur les mots-clés.

Les résultats sont fusionnés grâce à **Reciprocal Rank Fusion (RRF)** afin de combiner les classements des deux retrievers.

### 3.4. Reranking

Un modèle Cross-Encoder réévalue les passages récupérés afin de classer les résultats selon leur pertinence par rapport à la question.

Modèle utilisé :

`cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`

Configuration :
- 15 candidats récupérés par les retrievers.
- Fusion des résultats avec RRF.
- 10 passages conservés après reranking.
- Jusqu'à 5 chunks sélectionnés pour construire le contexte.

### 3.5. Génération des réponses

- Fournisseur LLM : Ollama.
- Modèle : `gemma3:4b`.
- Construction du contexte avec ContextBuilder.
- Prompt strict pour favoriser la fidélité aux documents.
- Citations des sources et des numéros de page.
- Gestion des informations insuffisantes et des questions hors corpus.

## 4. Technologies utilisées

| Catégorie | Technologies |
|---|---|
| Langage | Python 3.12 |
| Interface | Streamlit |
| Embeddings | Sentence Transformers |
| Vector Store | ChromaDB |
| Recherche lexicale | BM25 |
| Fusion | Reciprocal Rank Fusion |
| Reranking | Cross-Encoder |
| LLM | Ollama / Gemma 3:4b |
| OCR | PaddleOCR |
| Extraction PDF | PyMuPDF |

## 5. Structure du projet

```text
MediRAG-AI/
│
├── app.py
├── main.py
├── README.md
├── requirements.txt
├── .gitignore
│
├── app/
│   └── streamlit_app.py
│
├── data/
│   └── processed/
│       ├── chunks.jsonl
│       └── image_descriptions.json
│
└── src/
    ├── embeddings/
    │   ├── embedding_model.py
    │   └── index_documents.py
    │
    ├── evaluation/
    ├── generation/
    │   ├── context_builder.py
    │   ├── llm_generator.py
    │   └── prompt_template.py
    │
    ├── ingestion/
    ├── processing/
    ├── retrieval/
    │   ├── bm25_retriever.py
    │   ├── hybrid_retriever.py
    │   ├── reranker.py
    │   └── retriever.py
    │
    └── vectorstore/
        └── chroma_store.py
```

## 6. Installation et lancement

### 6.1. Prérequis

- Python 3.12.
- Git.
- Ollama installé.
- Une connexion Internet pour le téléchargement initial des modèles.

### 6.2. Cloner le dépôt

```bash
git clone https://github.com/najet-ben-abi-ellotef/MediRAG-AI.git
cd MediRAG-AI
```

### 6.3. Créer et activer l'environnement virtuel

Sous Windows PowerShell :

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

### 6.4. Installer les dépendances

```bash
pip install -r requirements.txt
```

### 6.5. Préparer le modèle LLM

Télécharger Gemma 3:4b :

```bash
ollama pull gemma3:4b
```

Ollama doit être actif pour permettre la génération des réponses.

Si le service n'est pas déjà lancé en arrière-plan :

```bash
ollama serve
```

### 6.6. Préparer et indexer les données

Le fichier `data/processed/chunks.jsonl` contient les chunks prétraités du corpus documentaire.

Les PDF originaux ne sont pas inclus dans le dépôt GitHub. Ils sont nécessaires pour reproduire l'extraction et le prétraitement depuis les documents sources, mais ne sont pas nécessaires pour reconstruire la base vectorielle à partir du fichier JSONL déjà fourni.

Pour reconstruire la collection ChromaDB et générer les embeddings, exécuter :

```bash
python -m src.embeddings.index_documents
```

Ce script effectue les opérations suivantes :

1. Charge les chunks depuis `data/processed/chunks.jsonl`.
2. Génère leurs embeddings avec Sentence Transformers.
3. Reconstruit la collection ChromaDB `neuromind_documents`.
4. Enregistre les textes, embeddings et métadonnées.
5. Vérifie que le nombre de vecteurs indexés correspond au nombre de chunks.

**Attention :** cette opération supprime et recrée la collection existante. Elle doit être exécutée lorsque la base vectorielle n'est pas encore disponible ou lorsqu'une réindexation est souhaitée.

### 6.7. Lancer l'application

Depuis la racine du projet, avec l'environnement virtuel activé :

```bash
streamlit run app.py
```

L'application est accessible à l'adresse :

`http://localhost:8501`

## 7. Tests et évaluation

Le projet comprend plusieurs modules de test et d'évaluation pour examiner :

- La qualité du prétraitement et du chunking.
- La recherche sémantique.
- La recherche lexicale BM25.
- La recherche hybride.
- Le classement des passages avec le Cross-Encoder.
- La génération de réponses documentées.
- Le comportement face aux questions absentes du corpus.

## 8. Sécurité et limites

NeuroMind AI est un outil de recherche documentaire à vocation académique et pédagogique.

- Il ne réalise aucun diagnostic médical.
- Les réponses dépendent de la qualité et de la couverture du corpus.
- Les informations générées ne remplacent pas une consultation médicale.
- Certains passages récupérés peuvent être indirectement pertinents.
- Une réponse peut être partielle lorsque les documents ne contiennent pas suffisamment d'informations.

## 9. Auteur

**Projet académique : NeuroMind AI — MediRAG AI**

Thématique : Intelligence artificielle, RAG, NLP et neurologie.

**GitHub :** https://github.com/najet-ben-abi-ellotef/MediRAG-AI