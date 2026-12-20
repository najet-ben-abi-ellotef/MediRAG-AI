
from pathlib import Path
import pymupdf

from src.ingestion.pdf_loader import detect_page_images

PDF_PATH = Path("data/documents/World-Alzheimer-Report-2025.pdf")

doc = pymupdf.open(PDF_PATH)

print(f"Nombre de pages : {len(doc)}")

for page_number, page in enumerate(doc, start=1):

    images = detect_page_images(page)

    if images:
        print(f"\nPage {page_number}")
        print(f"Nombre d'images : {len(images)}")

        for index, img in enumerate(images, start=1):
            print(
                f"Image {index}: "
                f"{img['width']}x{img['height']} "
                f"| Surface : {img['area']}"
            )

doc.close()
