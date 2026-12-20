from pathlib import Path
from ollama import chat

# Image à analyser
IMAGE_PATH = Path("data/processed/image_review/page_008.png")

# Vérifier que l'image existe
if not IMAGE_PATH.exists():
    raise FileNotFoundError(f"Image introuvable : {IMAGE_PATH}")

# Envoyer l'image à Gemma 3
response = chat(
    model="gemma3:4b",
    messages=[
        {
            "role": "user",
            "content": """
            Analyse cette image provenant d'un document médical
            sur la maladie d'Alzheimer.

            1. Décris les éléments visuels.
            2. Identifie les éventuels textes.
            3. Explique le message principal de l'image.
            4. Ne fais aucune supposition médicale.
            """,
            "images": [str(IMAGE_PATH)]
        }
    ]
)

# Afficher le résultat
print("\n===== ANALYSE DE L'IMAGE =====\n")
print(response.message.content)