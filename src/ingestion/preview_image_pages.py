
from pathlib import Path
import pymupdf

PDF_PATH = Path("data/documents/World-Alzheimer-Report-2025.pdf")

OUTPUT_DIR = Path("data/processed/image_review")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

doc = pymupdf.open(PDF_PATH)

print("Génération des aperçus des pages contenant des images...")

for page_index, page in enumerate(doc):

    images = page.get_image_info(xrefs=True)

    if not images:
        continue

    page_number = page_index + 1

    # Générer une image de prévisualisation de la page entière
    pix = page.get_pixmap(
        matrix=pymupdf.Matrix(0.8, 0.8),
        alpha=False
    )

    output_path = OUTPUT_DIR / f"page_{page_number:03d}.png"
    pix.save(output_path)

    print(f"Page {page_number} sauvegardée : {output_path}")

doc.close()

print("\nPrévisualisation terminée.")
