
from pathlib import Path

from src.ingestion.pdf_loader import extract_pdf_info
from src.processing.preprocessing import split_content_and_references

pdf_path = Path("data/documents/World-Alzheimer-Report-2025.pdf")

result = extract_pdf_info(pdf_path)

pages_to_test = [10, 16, 22, 25, 32]

for page_number in pages_to_test:

    page = next(
        (
            p for p in result["extracted_pages"]
            if p["metadata"].get("page") == page_number
        ),
        None
    )

    if page is None:
        print(f"Page {page_number} introuvable.")
        continue

    content, references = split_content_and_references(
        page["content"]
    )

    print(f"\n{'=' * 50}")
    print(f"PAGE {page_number}")
    print(f"{'=' * 50}")

    print("\n--- CONTENU MÉDICAL ---")
    print(content[-500:])

    print("\n--- RÉFÉRENCES ---")
    print(references[:500] if references else "Aucune référence détectée")

    print("\nLongueur contenu :", len(content))
    print("Longueur références :", len(references))
