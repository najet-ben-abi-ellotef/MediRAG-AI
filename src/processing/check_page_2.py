from pathlib import Path
import pymupdf

pdf_path = Path("data/documents/World-Alzheimer-Report-2025.pdf")
output_dir = Path("data/processed/image_review")
output_dir.mkdir(parents=True, exist_ok=True)

doc = pymupdf.open(pdf_path)

page = doc[1]  # Page 2 : index 1

pix = page.get_pixmap(
    matrix=pymupdf.Matrix(1.5, 1.5),
    alpha=False
)

output_path = output_dir / "page_002_check.png"
pix.save(output_path)

print(f"Page 2 enregistrée : {output_path}")

doc.close()