from pathlib import Path
from src.processing.ocr_processor import process_ocr_images

image_dir = Path("data/processed/image_review")

output_file = Path("data/processed/ocr_results/image_ocr_results.json")

process_ocr_images(
    image_dir=image_dir,
    source_pdf="World-Alzheimer-Report-2025.pdf",
    output_file=output_file
)