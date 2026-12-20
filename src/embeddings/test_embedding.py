from src.embeddings.embedding_model import EmbeddingModel

embedding_model = EmbeddingModel()

text = "Alzheimer's disease affects memory and cognitive functions."

vector = embedding_model.encode_text(text)

print("\n===== TEST EMBEDDING =====")
print("Dimension :", len(vector))
print("Premières valeurs :", vector[:10])
print("Nombre de valeurs :", len(vector))