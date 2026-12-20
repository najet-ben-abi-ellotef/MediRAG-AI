def process_ocr_images(
    image_dir: Path,
    source_pdf: str,
    output_file: Path
) -> list:
    """
    Applique OCR sur toutes les images PNG d'un dossier
    et sauvegarde les résultats dans un fichier JSON.
    """

    results = []

    image_paths = sorted(image_dir.glob("*.png"))

    print(f"{len(image_paths)} images trouvées.")

    for image_path in image_paths:

        try:
            page_number = int(image_path.stem.split("_")[1])

            print(f"Analyse de la page {page_number}...")

            text = extract_text_from_image(image_path)

            results.append({
                "source": source_pdf,
                "page": page_number,
                "image": image_path.name,
                "extracted_text": text,
                "method": "PaddleOCR"
            })

        except Exception as e:
            print(f"Erreur sur {image_path.name} : {e}")

    output_file.parent.mkdir(parents=True, exist_ok=True)

    with output_file.open("w", encoding="utf-8") as file:
        json.dump(results, file, ensure_ascii=False, indent=4)

    print(f"\nOCR terminé : {len(results)} pages enregistrées.")
    print(f"Résultat : {output_file}")

    return results