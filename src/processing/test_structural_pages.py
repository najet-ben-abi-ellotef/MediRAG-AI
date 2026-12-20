
from pathlib import Path

from src.ingestion.pdf_loader import extract_pdf_info

documents = {
    "WHO_Global_Action_Plan_Public_Health_Response_to_Dementia_2017-2025.pdf": [1, 2, 8],
    "WHO_Guidelines_Risk_Reduction_Cognitive_Decline_Dementia_2026.pdf": [1],
    "World-Alzheimer-Report-2025.pdf": [1, 3, 6, 29, 56, 143],
}

for filename, page_numbers in documents.items():

    print("\n" + "=" * 70)
    print("DOCUMENT :", filename)
    print("=" * 70)

    result = extract_pdf_info(Path("data/documents") / filename)

    for page_number in page_numbers:

        page = next(
            (
                p for p in result["extracted_pages"]
                if p["metadata"].get("page") == page_number
            ),
            None
        )

        if page:
            print(f"\n--- PAGE {page_number} ---")
            print(page["content"][:1200])
