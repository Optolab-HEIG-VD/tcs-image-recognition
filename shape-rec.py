"""Détecte et mesure les zones lumineuses dans des images à fond sombre.

Le script parcourt récursivement un dossier d'images, sépare les pixels non
noirs en régions connexes, mesure chaque région et enregistre les résultats
dans un CSV par image. Il écrit également un masque PNG 16 bits qui associe
chaque pixel détecté à son numéro de zone.

Utilisation simple depuis le dossier du projet :

    python shape-rec.py

Les valeurs par défaut lisent les images du dossier ``images`` et écrivent
les résultats dans ``output``. Pour changer les chemins ou les seuils :

    python shape-rec.py --input images --output output --min-area 200

Paramètres importants :
    --black-threshold : niveau maximal interprété comme noir.
    --intensity-step  : largeur des classes de luminosité.
    --min-area        : nombre minimal de pixels pour conserver une zone.
    --smooth-size     : taille du filtre médian de réduction du bruit.

Le résultat dépend du contraste, du bruit, de la résolution et des réglages
de prise de vue. Les zones sont des groupes de pixels connexes, pas une
reconnaissance sémantique d'objets : si des éléments touchent ou ont des
luminosités proches, l'algorithme peut les réunir.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np


# Extensions d'images recherchées récursivement dans le dossier d'entrée.
IMAGE_EXTENSIONS = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff"}
# Schéma CSV, dans l'ordre d'écriture :
# - image : chemin de l'image relatif au dossier d'entrée ;
# - zone : identifiant entier, également utilisé dans le masque PNG ;
# - area_pixels : nombre exact de pixels appartenant à la zone ;
# - mean_intensity, min_intensity, max_intensity : statistiques calculées sur
#   les valeurs natives des pixels, avant lissage ;
# - x, y, width, height : rectangle englobant, origine en haut à gauche et
#   coordonnées exprimées en pixels.
CSV_FIELDS = (
    "image",
    "zone",
    "area_pixels",
    "mean_intensity",
    "min_intensity",
    "max_intensity",
    "x",
    "y",
    "width",
    "height",
)


def read_grayscale(image_path: Path) -> np.ndarray:
    """Charge une image et renvoie ses niveaux de gris en 8 ou 16 bits.

    OpenCV lit les fichiers couleur en BGR (et non en RGB). Ils sont convertis
    en niveaux de gris avec la pondération standard de ``cv2.cvtColor``. Les
    canaux alpha d'une image BGRA sont ignorés pour cette conversion.

    Args:
        image_path: Chemin du fichier image à lire.

    Returns:
        Tableau NumPy 2D de type ``uint8`` ou ``uint16``.

    Raises:
        ValueError: Si OpenCV ne peut pas lire l'image, si son nombre de canaux
            n'est pas pris en charge, ou si sa profondeur n'est ni 8 ni 16 bits.
    """
    image = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise ValueError(f"Image illisible ou format non reconnu : {image_path}")

    if image.ndim == 2:
        grayscale = image
    elif image.ndim == 3 and image.shape[2] == 3:
        grayscale = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    elif image.ndim == 3 and image.shape[2] == 4:
        grayscale = cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
    else:
        raise ValueError(f"Nombre de canaux non pris en charge : {image_path}")

    if grayscale.dtype not in (np.uint8, np.uint16):
        raise ValueError(
            f"Profondeur d'image non prise en charge ({grayscale.dtype}) : "
            f"{image_path}"
        )
    return grayscale


def find_zones(
    grayscale: np.ndarray,
    black_threshold: int,
    intensity_step: int,
    min_area: int,
    smooth_size: int,
) -> tuple[list[dict[str, int | float]], np.ndarray]:
    """Segmente une image et renvoie les mesures ainsi qu'un masque étiqueté.

    Étapes de traitement :

    1. Les pixels dont l'intensité est inférieure ou égale au seuil noir sont
       exclus de la détection.
    2. Un filtre médian réduit les fluctuations locales avant la classification
       en bandes de luminosité. Les mesures finales restent calculées sur
       l'image originale.
    3. Les pixels très lumineux (au moins 70 % de l'intensité maximale observée)
       sont regroupés en composantes connexes avant la classification en bandes.
       Cela aide à conserver une bande réfléchissante traversant plusieurs
       classes. Seules les composantes brillantes atteignant déjà ``min_area``
       sont extraites à cette étape.
    4. Les pixels restants sont classés par pas d'intensité. Les pixels connexes
       d'une même classe forment des zones candidates ; les candidats plus
       petits que ``min_area`` sont rejetés avant la fusion.
    5. Parmi les candidats conservés, ceux qui se touchent et dont les
       luminosités moyennes diffèrent d'au plus la moitié du pas sont fusionnés.
       Les fusions peuvent s'enchaîner de proche en proche.
    6. Les mesures des groupes finaux sont calculées à partir des pixels
       originaux, puis ces groupes reçoivent des numéros consécutifs.

    Une connexion diagonale compte comme un contact (connectivité 8). Chaque
    pixel ne peut recevoir qu'une seule étiquette ; les pixels noirs, le bruit
    sous le seuil et les candidats rejetés conservent l'étiquette zéro.

    Args:
        grayscale: Image 2D de niveaux de gris, de type ``uint8`` ou ``uint16``.
        black_threshold: Les pixels de valeur inférieure ou égale sont exclus.
        intensity_step: Largeur d'une classe de luminosité dans l'échelle de
            valeurs de l'image. Sur une image 8 bits, 24 regroupe les valeurs
            en classes espacées de 24 niveaux environ.
        min_area: Surface minimale d'une zone conservée, en pixels.
        smooth_size: Taille du filtre médian. Doit valoir 1 (désactivé) ou un
            entier impair positif. Pour le 16 bits, le filtre peut être appliqué
            en plusieurs passes car OpenCV ne prend pas en charge toutes les
            tailles de filtre médian 16 bits en une seule passe.

    Returns:
        Un tuple ``(zones, zone_labels)`` :

        * ``zones`` est une liste de dictionnaires de mesures ; chaque entrée
          contient le numéro de zone, sa surface, ses intensités et son rectangle
          englobant.
        * ``zone_labels`` est une image ``uint16`` de même taille : zéro signifie
          « aucune zone » et chaque valeur positive correspond au numéro de
          zone de la colonne ``zone`` du CSV.

    Raises:
        ValueError: Si un paramètre est invalide ou s'il y a trop de zones pour
            enregistrer leurs étiquettes sur 16 bits.
        RuntimeError: Si une incohérence révèle un chevauchement ou des
            étiquettes dupliquées.
    """
    max_intensity = int(np.iinfo(grayscale.dtype).max)
    if not 0 <= black_threshold < max_intensity:
        raise ValueError(
            f"Le seuil noir doit être compris entre 0 et {max_intensity - 1}."
        )
    if intensity_step < 1:
        raise ValueError("Le pas de luminosité doit être supérieur ou égal à 1.")
    if min_area < 1:
        raise ValueError("La surface minimale doit être supérieure ou égale à 1.")
    if smooth_size < 1 or (smooth_size != 1 and smooth_size % 2 == 0):
        raise ValueError("La taille de lissage doit être 1 ou un nombre impair.")

    object_mask = grayscale > black_threshold
    if not np.any(object_mask):
        return [], np.zeros(grayscale.shape, dtype=np.uint16)

    if smooth_size == 1:
        segmentation_image = grayscale
    elif grayscale.dtype == np.uint8:
        segmentation_image = cv2.medianBlur(grayscale, smooth_size)
    else:
        segmentation_image = grayscale
        remaining_size = smooth_size
        while remaining_size > 5:
            segmentation_image = cv2.medianBlur(segmentation_image, 5)
            remaining_size -= 4
        if remaining_size > 1:
            segmentation_image = cv2.medianBlur(
                segmentation_image, remaining_size
            )

    # Le décalage de la moitié du pas place les limites des classes à mi-chemin
    # entre deux valeurs centrales ; il évite de couper systématiquement une
    # intensité donnée au bord d'une classe.
    intensity_bands = (
        segmentation_image.astype(np.uint32) + intensity_step // 2
    ) // intensity_step
    candidate_labels = np.zeros(grayscale.shape, dtype=np.int32)
    pending_zones: list[dict[str, int | float]] = []

    def add_candidate(mask: np.ndarray) -> None:
        """Enregistre une composante candidate sans chevaucher les précédentes."""
        area = int(np.count_nonzero(mask))
        candidate_id = len(pending_zones) + 1
        if candidate_id > np.iinfo(np.uint16).max:
            raise ValueError("Trop de zones pour enregistrer les masques de sortie.")
        if np.any(candidate_labels[mask] != 0):
            raise RuntimeError("Les zones détectées se chevauchent.")

        y_coordinates, x_coordinates = np.nonzero(mask)
        component_pixels = grayscale[mask]
        candidate_labels[mask] = candidate_id
        x = int(np.min(x_coordinates))
        y = int(np.min(y_coordinates))
        pending_zones.append(
            {
                "candidate_id": candidate_id,
                "area_pixels": area,
                "mean_intensity": round(float(np.mean(component_pixels)), 2),
                "min_intensity": int(np.min(component_pixels)),
                "max_intensity": int(np.max(component_pixels)),
                "x": x,
                "y": y,
                "width": int(np.max(x_coordinates) - x + 1),
                "height": int(np.max(y_coordinates) - y + 1),
            }
        )

    # Première passe : extraire les zones très lumineuses directement sur
    # l'image originale. Cette passe précède le découpage en bandes pour éviter
    # de fragmenter les reflets connectés dont les intensités varient.
    peak_intensity = int(np.max(grayscale[object_mask]))
    bright_threshold = max(
        black_threshold + 1, int(round(peak_intensity * 0.7))
    )
    bright_mask = np.logical_and(object_mask, grayscale >= bright_threshold).astype(
        np.uint8
    )
    bright_count, bright_labels, bright_stats, _ = cv2.connectedComponentsWithStats(
        bright_mask, connectivity=8
    )
    for component in range(1, bright_count):
        if int(bright_stats[component, cv2.CC_STAT_AREA]) < min_area:
            continue
        add_candidate(bright_labels == component)

    # Deuxième passe : enlever les pixels déjà attribués aux reflets très
    # lumineux, puis segmenter le reste dans chaque classe de luminosité.
    remaining_mask = np.logical_and(object_mask, candidate_labels == 0)
    for band in np.unique(intensity_bands[remaining_mask]):
        band_mask = np.logical_and(
            remaining_mask, intensity_bands == band
        ).astype(np.uint8)
        component_count, labels, stats, _ = cv2.connectedComponentsWithStats(
            band_mask, connectivity=8
        )
        for component in range(1, component_count):
            if int(stats[component, cv2.CC_STAT_AREA]) < min_area:
                continue
            add_candidate(labels == component)

    # Fusion locale des candidats contigus de luminosité semblable. La structure
    # « union-find » stockée dans parents permet de rattacher plusieurs zones à
    # une même racine sans recopier leurs pixels à chaque fusion.
    parents = list(range(len(pending_zones) + 1))
    candidate_means = {
        int(zone["candidate_id"]): float(zone["mean_intensity"])
        for zone in pending_zones
    }

    def find_root(candidate_id: int) -> int:
        while parents[candidate_id] != candidate_id:
            parents[candidate_id] = parents[parents[candidate_id]]
            candidate_id = parents[candidate_id]
        return candidate_id

    # Comparer les paires de pixels voisines dans les quatre directions
    # indépendantes nécessaires pour couvrir contacts horizontaux, verticaux
    # et diagonaux, sans parcourir deux fois chaque paire.
    neighboring_pairs: set[tuple[int, int]] = set()
    for row_offset, column_offset in ((0, 1), (1, -1), (1, 0), (1, 1)):
        if column_offset == 1:
            first = candidate_labels[:-row_offset or None, :-1]
            second = candidate_labels[row_offset:, 1:]
        elif column_offset == -1:
            first = candidate_labels[:-1, 1:]
            second = candidate_labels[1:, :-1]
        else:
            first = candidate_labels[:-1, :]
            second = candidate_labels[1:, :]

        touching = (first != second) & (first > 0) & (second > 0)
        if np.any(touching):
            pairs = np.unique(
                np.sort(np.stack((first[touching], second[touching]), axis=1), axis=1),
                axis=0,
            )
            neighboring_pairs.update(
                (int(pair[0]), int(pair[1])) for pair in pairs
            )

    # Deux zones voisines sont fusionnées si leur luminosité moyenne calculée
    # sur les pixels d'origine diffère d'au plus la moitié d'une classe.
    merge_tolerance = intensity_step / 2
    for first_id, second_id in neighboring_pairs:
        if (
            abs(candidate_means[first_id] - candidate_means[second_id])
            <= merge_tolerance
        ):
            first_root = find_root(first_id)
            second_root = find_root(second_id)
            if first_root != second_root:
                parents[second_root] = first_root

    # Remplacer les étiquettes initiales par les racines des groupes fusionnés,
    # puis recalculer toutes les mesures sur les pixels regroupés.
    root_ids = np.arange(len(pending_zones) + 1, dtype=np.int32)
    for candidate_id in range(1, len(pending_zones) + 1):
        root_ids[candidate_id] = find_root(candidate_id)
    candidate_labels = root_ids[candidate_labels]

    merged_zones: list[dict[str, int | float]] = []
    for candidate_id in np.unique(candidate_labels):
        if candidate_id == 0:
            continue
        component_mask = candidate_labels == candidate_id
        y_coordinates, x_coordinates = np.nonzero(component_mask)
        component_pixels = grayscale[component_mask]
        x = int(np.min(x_coordinates))
        y = int(np.min(y_coordinates))
        merged_zones.append(
            {
                "candidate_id": int(candidate_id),
                "area_pixels": int(component_pixels.size),
                "mean_intensity": round(float(np.mean(component_pixels)), 2),
                "min_intensity": int(np.min(component_pixels)),
                "max_intensity": int(np.max(component_pixels)),
                "x": x,
                "y": y,
                "width": int(np.max(x_coordinates) - x + 1),
                "height": int(np.max(y_coordinates) - y + 1),
            }
        )
    pending_zones = merged_zones

    # Attribuer des numéros déterministes, du haut vers le bas puis de gauche
    # à droite. Ces numéros sont communs aux lignes CSV et au masque PNG.
    pending_zones.sort(
        key=lambda zone: (zone["y"], zone["x"], zone["mean_intensity"])
    )
    if len(pending_zones) > np.iinfo(np.uint16).max:
        raise ValueError("Trop de zones pour enregistrer les masques de sortie.")
    zones: list[dict[str, int | float]] = []
    zone_labels = np.zeros(grayscale.shape, dtype=np.uint16)
    for zone_number, zone in enumerate(pending_zones, start=1):
        zone_mask = candidate_labels == zone["candidate_id"]
        zone_labels[zone_mask] = zone_number
        zones.append(
            {
                key: value
                for key, value in zone.items()
                if key != "candidate_id"
            }
            | {"zone": zone_number}
        )

    if len(np.unique(zone_labels)) != len(zones) + 1:
        raise RuntimeError("Le masque de zones contient un chevauchement ou une zone invalide.")
    return zones, zone_labels


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Définit les options et renvoie les valeurs choisies par l'utilisateur.

    Les chemins par défaut sont construits à partir du dossier qui contient ce
    fichier Python. Ils ne dépendent donc pas du dossier courant du terminal.

    Options proposées :

    * ``--input`` : dossier des images, parcouru récursivement.
    * ``--output`` : dossier où créer les CSV et masques.
    * ``--black-threshold`` : valeur en niveaux de gris sous laquelle un pixel
      est exclu comme noir (10 par défaut).
    * ``--intensity-step`` : largeur des classes d'intensité ; si l'option est
      omise, le programme utilise 24 niveaux sur 8 bits et l'équivalent à
      l'échelle 16 bits.
    * ``--min-area`` : surface minimale d'un candidat conservé (200 pixels par
      défaut). Le filtrage se fait avant la fusion des candidats.
    * ``--smooth-size`` : taille impaire du filtre médian (5 par défaut) ; 1
      désactive le lissage.

    Args:
        argv: Arguments facultatifs à analyser. Si la valeur est ``None``,
            ``argparse`` lit directement les arguments du terminal.

    Returns:
        Un objet ``argparse.Namespace`` contenant les chemins et paramètres.
    """
    script_directory = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description=(
            "Repère les zones lumineuses d'images sur fond noir et "
            "exporte leur surface et leur luminosité dans un fichier CSV."
        )
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=script_directory / "images",
        help="Dossier d'images à analyser (par défaut : ./images).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=script_directory / "output",
        help="Dossier de résultats (par défaut : ./output).",
    )
    parser.add_argument(
        "--black-threshold",
        type=int,
        default=10,
        help=(
            "Pixels de luminosité inférieure ou égale à ce seuil considérés "
            "comme noirs (unité caméra, défaut : 10)."
        ),
    )
    parser.add_argument(
        "--intensity-step",
        type=int,
        default=None,
        help=(
            "Largeur des bandes de luminosité en unités caméra "
            "(défaut : 24 niveaux sur 8 bits, pour regrouper les luminosités proches)."
        ),
    )
    parser.add_argument(
        "--min-area",
        type=int,
        default=200,
        help="Surface minimale d'une zone en pixels (défaut : 200).",
    )
    parser.add_argument(
        "--smooth-size",
        type=int,
        default=5,
        help=(
            "Taille impaire du filtre de réduction du bruit (1 désactive le filtre, "
            "défaut : 5)."
        ),
    )
    return parser.parse_args(argv)


def run(
    input_directory: Path,
    output_directory: Path,
    black_threshold: int,
    intensity_step: int | None,
    min_area: int,
    smooth_size: int,
) -> int:
    """Analyse les images du dossier d'entrée et écrit un résultat par image.

    La recherche d'images est récursive. Seules les extensions répertoriées
    dans ``IMAGE_EXTENSIONS`` sont traitées. La hiérarchie des sous-dossiers
    est conservée dans ``output`` : par exemple, ``images/groupe/a.png``
    génère ``output/groupe/a.csv`` et ``output/groupe/a.zones.png``.

    Le CSV contient une ligne par zone et les colonnes définies dans
    ``CSV_FIELDS``. Si aucune zone n'est détectée, le CSV contient tout de même
    son en-tête. Le masque PNG est une image 16 bits : 0 signifie qu'un pixel
    n'appartient à aucune zone, et une valeur positive indique le numéro de
    zone correspondant à la colonne ``zone`` du CSV.

    Args:
        input_directory: Dossier racine contenant les images à analyser.
        output_directory: Dossier racine où enregistrer les résultats.
        black_threshold: Valeur maximale considérée comme noire.
        intensity_step: Largeur des classes de luminosité, ou ``None`` pour
            appliquer la valeur par défaut adaptée à la profondeur de l'image.
        min_area: Surface minimale en pixels appliquée à chaque candidat avant
            le regroupement des candidats similaires.
        smooth_size: Taille du filtre médian ; 1 désactive le filtre.

    Returns:
        Nombre de fichiers image traités.

    Raises:
        ValueError: Si le dossier d'entrée n'existe pas ou ne contient aucune
            image reconnue. Les fonctions de lecture et de segmentation peuvent
            également lever cette exception pour des données invalides.
        OSError: Si la création du dossier ou l'écriture d'un résultat échoue.
    """
    if not input_directory.is_dir():
        raise ValueError(f"Le dossier d'images n'existe pas : {input_directory}")

    image_paths = sorted(
        path
        for path in input_directory.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not image_paths:
        raise ValueError(f"Aucune image trouvée dans : {input_directory}")

    output_directory.mkdir(parents=True, exist_ok=True)
    for image_path in image_paths:
        grayscale = read_grayscale(image_path)
        step = intensity_step
        if step is None:
            # 24 est exprimé sur l'échelle 8 bits. Pour du 16 bits, on conserve
            # la même finesse relative en multipliant par 65535 / 255.
            step = (
                24
                if grayscale.dtype == np.uint8
                else (24 * int(np.iinfo(grayscale.dtype).max) + 254) // 255
            )

        zones, zone_labels = find_zones(
            grayscale, black_threshold, step, min_area, smooth_size
        )
        relative_path = image_path.relative_to(input_directory)
        output_file = (output_directory / relative_path).with_suffix(".csv")
        output_file.parent.mkdir(parents=True, exist_ok=True)
        # Une ligne par zone. Les coordonnées sont des pixels, l'origine est
        # le coin supérieur gauche, et les intensités restent dans l'échelle
        # de valeurs native (0-255 ou 0-65535).
        rows: list[dict[str, str | int | float]] = []
        for zone in zones:
            rows.append(
                {
                    "image": str(relative_path),
                    **zone,
                }
            )
        with output_file.open("w", newline="", encoding="utf-8-sig") as csv_file:
            writer = csv.DictWriter(csv_file, fieldnames=CSV_FIELDS)
            writer.writeheader()
            writer.writerows(rows)
        # Sauvegarder le masque étiqueté à côté du CSV. Le visualiseur s'en sert
        # pour colorier exactement les pixels de chaque région, sans refaire la
        # segmentation.
        label_file = output_file.with_name(f"{output_file.stem}.zones.png")
        if not cv2.imwrite(str(label_file), zone_labels):
            raise OSError(f"Impossible d'enregistrer les masques : {label_file}")
        print(f"{image_path.name} : {len(zones)} zone(s)")

    print(f"Résultats enregistrés dans : {output_directory}")
    return len(image_paths)


def main(argv: Sequence[str] | None = None) -> int:
    """Point d'entrée : lit les options, lance le traitement et rapporte l'échec.

    Les erreurs d'accès aux fichiers et les erreurs de paramètres sont
    transformées en message préfixé par « Erreur » et provoquent un code de
    sortie non nul. Les exceptions inattendues ne sont pas masquées.

    Args:
        argv: Arguments facultatifs, utiles notamment pour les tests.

    Returns:
        Code de sortie 0 lorsque toutes les images ont été traitées.
    """
    args = parse_args(argv)
    try:
        run(
            args.input,
            args.output,
            args.black_threshold,
            args.intensity_step,
            args.min_area,
            args.smooth_size,
        )
    except (OSError, ValueError) as error:
        raise SystemExit(f"Erreur : {error}") from error
    return 0


if __name__ == "__main__":
    raise SystemExit(main())