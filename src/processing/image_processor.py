
from pathlib import Path
import json
from ollama import chat


def analyze_image(image_path: Path) -> str:
    """
    Analyse une image avec Gemma 3 et retourne sa description.
    """

    if not image_path.exists():
        raise FileNotFoundError(f"Image introuvable : {image_path}")

    response = chat(
        model="gemma3:4b",
        messages=[
            {
                "role": "user",
                "content": """
                Analyse cette page d'un document médical sur Alzheimer.

                1. Décris les éléments visuels importants.
                2. Identifie les schémas, graphiques et illustrations.
                3. Explique leur message principal.
                4. Distingue les informations visibles des interprétations.
                5. Ne complète pas les textes illisibles.
                6. Ne fais aucune supposition médicale.
                """,
                "images": [str(image_path)]
            }
        ]
    )

    return response.message.content


def process_images(
    image_dir: Path,
    output_file: Path,
    source_pdf: str
) -> list:
    """
    Analyse toutes les images PNG d'un dossier
    et sauvegarde les descriptions dans un fichier JSON.
    """

    results = []

    # 1. Récupérer toutes les images PNG
    image_paths = sorted(image_dir.glob("*.png"))

    if not image_paths:
        print(f"Aucune image trouvée dans : {image_dir}")
        return results

    print(f"\n{len(image_paths)} images trouvées.")
    print("Début de l'analyse avec Gemma 3...\n")

    # 2. Parcourir toutes les images
    for index, image_path in enumerate(image_paths, start=1):

        print(f"[{index}/{len(image_paths)}] Analyse de {image_path.name}...")

        try:
            # 3. Analyser l'image
            description = analyze_image(image_path)

            # 4. Extraire le numéro de page
            try:
                page_number = int(image_path.stem.split("_")[1])
            except (IndexError, ValueError):
                page_number = None

            # 5. Ajouter le résultat à la liste
            results.append({
                "source": source_pdf,
                "page": page_number,
                "image": image_path.name,
                "description": description,
                "model": "gemma3:4b"
            })

            print(f"Page {page_number} analysée avec succès.")

        except Exception as e:
            print(f"Erreur lors de l'analyse de {image_path.name} : {e}")

    # 6. Créer le dossier de destination
    output_file.parent.mkdir(parents=True, exist_ok=True)

    # 7. Enregistrer toutes les descriptions dans JSON
    with output_file.open("w", encoding="utf-8") as file:
        json.dump(results, file, ensure_ascii=False, indent=4)

    print("\n========== RÉSULTAT ==========")
    print(f"Images trouvées : {len(image_paths)}")
    print(f"Images analysées : {len(results)}")
    print(f"Images en erreur : {len(image_paths) - len(results)}")
    print(f"Fichier JSON : {output_file}")

    return results
