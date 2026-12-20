from pathlib import Path
import pymupdf

pdf_path = Path("data/documents/World-Alzheimer-Report-2025.pdf")

doc = pymupdf.open(pdf_path)

print(f"Nombre total de pages : {len(doc)}")

pages_with_text = 0
empty_pages = []

for index, page in enumerate(doc):
    text = page.get_text().strip()

    if text:
        pages_with_text += 1
    else:
        empty_pages.append(index + 1)

print("\n===== BILAN DE L'EXTRACTION =====")
print(f"Pages contenant du texte : {pages_with_text}")
print(f"Pages sans texte : {len(empty_pages)}")
print(f"Pages sans texte : {empty_pages}")

doc.close()