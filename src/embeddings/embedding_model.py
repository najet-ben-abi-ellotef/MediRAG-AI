
from sentence_transformers import SentenceTransformer

# Modèle multilingue français / anglais
MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


class EmbeddingModel:

    def __init__(self):
        print("Chargement du modèle d'embedding...")

        self.model = SentenceTransformer(MODEL_NAME)

        self.dimension = self.model.get_embedding_dimension()

        print("Modèle chargé :", MODEL_NAME)
        print("Dimension des vecteurs :", self.dimension)

    def encode_texts(self, texts):
        return self.model.encode(
            texts,
            batch_size=16,
            show_progress_bar=True,
            normalize_embeddings=True
        )

    def encode_query(self, query):
        return self.model.encode(
            query,
            normalize_embeddings=True
        )


if __name__ == "__main__":
    embedding_model = EmbeddingModel()

    texts = [
        "La maladie d'Alzheimer affecte la mémoire.",
        "Alzheimer's disease affects memory."
    ]

    vectors = embedding_model.encode_texts(texts)

    print("\n===== TEST DES EMBEDDINGS =====")
    print("Nombre de textes :", len(texts))
    print("Dimension :", vectors.shape)
    print("Premier vecteur :")
    print(vectors[0][:10])
