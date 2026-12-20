
from pathlib import Path
from src.processing.image_processor import process_images

# Dossier contenant toutes les images
image_dir = Path("data/processed/image_review")

# Fichier de sortie
output_file = Path("data/processed/image_descriptions.json")

# Lancer l'analyse de toutes les images
process_images(
    image_dir=image_dir,
    output_file=output_file,
    source_pdf="World-Alzheimer-Report-2025.pdf"
)
