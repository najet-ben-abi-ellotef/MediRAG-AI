
from pathlib import Path

from src.ingestion.pdf_loader import (
    extract_pdf_info,
    get_document_type
)

PDF_DIR = Path("data/documents")

for pdf_path in PDF_DIR.glob("*.pdf"):

    print("\n" + "=" * 60)
    print(pdf_path.name)

    print("Type :", get_document_type(pdf_path.name))

    result = extract_pdf_info(pdf_path)

    if result["status"] == "error":
        print("ERREUR :", result["error"])
        continue

    for page in result["extracted_pages"]:

        metadata = page["metadata"]

        print(
            f"Page {metadata['page']:3} | "
            f"{metadata['page_type']:15} | "
            f"Indexation : {metadata['include_in_index']}"
        )
