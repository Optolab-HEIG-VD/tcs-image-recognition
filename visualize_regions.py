"""Create annotated images from the per-image region CSV files."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np


REQUIRED_FIELDS = (
    "image",
    "zone",
    "area_pixels",
    "mean_intensity",
    "x",
    "y",
    "width",
    "height",
)


def load_display_image(image_path: Path) -> np.ndarray:
    """Load an image as 8-bit BGR so it can be annotated and saved."""
    image = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise ValueError(f"Image illisible ou format non reconnu : {image_path}")

    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    elif image.ndim == 3 and image.shape[2] == 4:
        image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    elif image.ndim == 3 and image.shape[2] != 3:
        raise ValueError(f"Nombre de canaux non pris en charge : {image_path}")

    if image.dtype == np.uint16:
        image = cv2.convertScaleAbs(image, alpha=255.0 / 65535.0)
    elif image.dtype != np.uint8:
        raise ValueError(
            f"Profondeur d'image non prise en charge ({image.dtype}) : "
            f"{image_path}"
        )
    return image


def read_zones(csv_path: Path) -> list[dict[str, int | float | str]]:
    with csv_path.open("r", newline="", encoding="utf-8-sig") as csv_file:
        reader = csv.DictReader(csv_file)
        missing_fields = set(REQUIRED_FIELDS) - set(reader.fieldnames or ())
        if missing_fields:
            missing = ", ".join(sorted(missing_fields))
            raise ValueError(f"Colonnes manquantes dans {csv_path} : {missing}")

        zones: list[dict[str, int | float | str]] = []
        for row_number, row in enumerate(reader, start=2):
            try:
                zones.append(
                    {
                        "image": row["image"],
                        "zone": int(row["zone"]),
                        "area_pixels": int(row["area_pixels"]),
                        "mean_intensity": float(row["mean_intensity"]),
                        "x": int(row["x"]),
                        "y": int(row["y"]),
                        "width": int(row["width"]),
                        "height": int(row["height"]),
                    }
                )
            except (TypeError, ValueError) as error:
                raise ValueError(
                    f"Valeur invalide à la ligne {row_number} de {csv_path}"
                ) from error
    return zones


def image_path_from_row(image_root: Path, image_value: str) -> Path:
    relative_image_path = Path(image_value)
    if relative_image_path.is_absolute():
        raise ValueError(f"Chemin d'image non relatif dans le CSV : {image_value}")

    resolved_root = image_root.resolve()
    resolved_image_path = (resolved_root / relative_image_path).resolve()
    if not resolved_image_path.is_relative_to(resolved_root):
        raise ValueError(f"Chemin d'image hors du dossier source : {image_value}")
    if not resolved_image_path.is_file():
        raise ValueError(f"Image source introuvable : {resolved_image_path}")
    return resolved_image_path


def zone_color(zone_number: int) -> tuple[int, int, int]:
    hue = (zone_number * 47) % 180
    color = cv2.cvtColor(
        np.uint8([[[hue, 220, 255]]]), cv2.COLOR_HSV2BGR
    )[0, 0]
    return int(color[0]), int(color[1]), int(color[2])


def annotate_image(
    image: np.ndarray,
    zones: list[dict[str, int | float | str]],
    zone_labels: np.ndarray,
) -> np.ndarray:
    if zone_labels.shape != image.shape[:2]:
        raise ValueError("Le masque des zones et l'image source ont des tailles différentes.")
    if zone_labels.dtype != np.uint16:
        raise ValueError("Le masque des zones doit être une image PNG 16 bits.")

    annotated = image.copy()
    image_height, image_width = annotated.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.45
    thickness = 1
    padding_x = 5
    padding_y = 4
    swatch_diameter = 10
    swatch_gap = 5
    gap = 6
    text_color = (255, 255, 255)
    occupied: list[tuple[int, int, int, int]] = []
    label_items: list[dict[str, object]] = []

    for zone in sorted(
        zones,
        key=lambda item: (
            int(item["y"]),
            int(item["x"]),
            int(item["zone"]),
        ),
    ):
        zone_number = int(zone["zone"])
        zone_mask = np.uint8(zone_labels == zone_number) * 255
        if not np.any(zone_mask):
            raise ValueError(f"Masque absent pour la zone {zone_number}.")

        color = zone_color(zone_number)
        overlay = np.empty_like(annotated)
        overlay[:] = color
        zone_pixels = zone_mask > 0
        annotated[zone_pixels] = cv2.addWeighted(
            annotated[zone_pixels], 0.65, overlay[zone_pixels], 0.35, 0
        )
        contours, _ = cv2.findContours(
            zone_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        cv2.drawContours(annotated, contours, -1, color, 1, cv2.LINE_8)

        label = (
            f"Z{zone_number} | {zone['area_pixels']} px | "
            f"L={zone['mean_intensity']:.1f}"
        )
        text_size, baseline = cv2.getTextSize(label, font, font_scale, thickness)
        label_width = (
            text_size[0]
            + padding_x * 2
            + swatch_diameter
            + swatch_gap
        )
        label_height = text_size[1] + baseline + padding_y * 2
        x, y, width, height = cv2.boundingRect(zone_mask)
        label_items.append(
            {
                "zone": zone_number,
                "label": label,
                "color": color,
                "anchor": (x + width // 2, y + height // 2),
                "bounds": (x, y, width, height),
                "size": (label_width, label_height),
                "text_size": text_size,
            }
        )

    if not label_items:
        return annotated

    def overlaps(
        candidate: tuple[int, int, int, int],
        previous: tuple[int, int, int, int],
    ) -> bool:
        return (
            candidate[0] < previous[2]
            and candidate[2] > previous[0]
            and candidate[1] < previous[3]
            and candidate[3] > previous[1]
        )

    fallback: list[dict[str, object]] = []
    for item in label_items:
        label_width, label_height = item["size"]  # type: ignore[misc]
        x, y, width, height = item["bounds"]  # type: ignore[misc]
        center_x, center_y = item["anchor"]  # type: ignore[misc]
        positions: list[tuple[int, int]] = []
        for offset in (gap, 14, 28, 48, 72, 104, 144):
            positions.extend(
                (
                    (center_x - label_width // 2, y - label_height - offset),
                    (center_x - label_width // 2, y + height + offset),
                    (x - label_width - offset, center_y - label_height // 2),
                    (x + width + offset, center_y - label_height // 2),
                    (x - label_width - offset, y - label_height - offset),
                    (x + width + offset, y - label_height - offset),
                    (x - label_width - offset, y + height + offset),
                    (x + width + offset, y + height + offset),
                )
            )

        placed = False
        for left, top in positions:
            rect = (left, top, left + label_width, top + label_height)
            if (
                left >= 0
                and top >= 0
                and rect[2] <= image_width
                and rect[3] <= image_height
                and not any(overlaps(rect, previous) for previous in occupied)
            ):
                item["rect"] = rect
                occupied.append(rect)
                placed = True
                break
        if not placed:
            fallback.append(item)

    fallback_row_height = (
        max(int(item["size"][1]) for item in fallback) + gap if fallback else 0
    )
    fallback_width = (
        max(int(item["size"][0]) for item in fallback) + gap * 2
        if fallback
        else 0
    )
    output_height = max(
        image_height,
        len(fallback) * fallback_row_height + gap * 2,
    )
    output = np.full(
        (output_height, image_width + fallback_width, 3),
        (24, 24, 24),
        dtype=np.uint8,
    )
    output[:image_height, :image_width] = annotated

    for index, item in enumerate(fallback):
        label_width, label_height = item["size"]  # type: ignore[misc]
        rect = (
            image_width + gap,
            gap + index * fallback_row_height,
            image_width + gap + label_width,
            gap + index * fallback_row_height + label_height,
        )
        item["rect"] = rect
        item["fallback"] = True

    for item in label_items:
        left, top, right, bottom = item["rect"]  # type: ignore[misc]
        color = item["color"]  # type: ignore[assignment]
        swatch_x = left + padding_x + swatch_diameter // 2
        swatch_y = (top + bottom) // 2
        cv2.circle(
            output,
            (swatch_x, swatch_y),
            swatch_diameter // 2,
            color,
            cv2.FILLED,
            cv2.LINE_AA,
        )
        text_size = item["text_size"]  # type: ignore[assignment]
        cv2.putText(
            output,
            str(item["label"]),
            (
                left + padding_x + swatch_diameter + swatch_gap,
                top + padding_y + text_size[1],
            ),
            font,
            font_scale,
            text_color,
            thickness,
            cv2.LINE_AA,
        )

    return output


def read_zone_labels(label_path: Path, image_shape: tuple[int, int]) -> np.ndarray:
    labels = cv2.imread(str(label_path), cv2.IMREAD_UNCHANGED)
    if labels is None:
        raise ValueError(
            f"Masque de zones introuvable : {label_path}. "
            "Relancez shape-rec.py pour le générer."
        )
    if labels.dtype != np.uint16 or labels.shape != image_shape:
        raise ValueError(f"Masque de zones invalide : {label_path}")
    return labels


def run(
    image_root: Path,
    results_directory: Path,
    visualization_directory: Path,
) -> int:
    if not image_root.is_dir():
        raise ValueError(f"Le dossier d'images n'existe pas : {image_root}")
    if not results_directory.is_dir():
        raise ValueError(f"Le dossier de résultats n'existe pas : {results_directory}")

    csv_paths = sorted(results_directory.rglob("*.csv"))
    if not csv_paths:
        raise ValueError(f"Aucun fichier CSV trouvé dans : {results_directory}")

    for csv_path in csv_paths:
        zones = read_zones(csv_path)
        if zones:
            source_path = image_path_from_row(image_root, str(zones[0]["image"]))
            if any(str(zone["image"]) != str(zones[0]["image"]) for zone in zones):
                raise ValueError(
                    f"Le fichier doit contenir les zones d'une seule image : "
                    f"{csv_path}"
                )
        else:
            relative_csv = csv_path.relative_to(results_directory)
            source_path = image_root / relative_csv.with_suffix(".png")
            if not source_path.is_file():
                matching_images = [
                    path
                    for path in image_root.rglob("*")
                    if path.is_file()
                    and path.with_suffix(".csv").relative_to(image_root)
                    == relative_csv
                ]
                if len(matching_images) != 1:
                    raise ValueError(
                        "Impossible d'identifier l'image source pour le CSV vide : "
                        f"{csv_path}"
                    )
                source_path = matching_images[0]

        source_image = load_display_image(source_path)
        label_path = csv_path.with_name(f"{csv_path.stem}.zones.png")
        zone_labels = read_zone_labels(label_path, source_image.shape[:2])
        csv_zone_ids = {int(zone["zone"]) for zone in zones}
        mask_zone_ids = {int(value) for value in np.unique(zone_labels) if value}
        if csv_zone_ids != mask_zone_ids:
            raise ValueError(
                f"Les zones du CSV et du masque ne correspondent pas : {csv_path}"
            )
        for zone in zones:
            actual_area = int(np.count_nonzero(zone_labels == int(zone["zone"])))
            if actual_area != int(zone["area_pixels"]):
                raise ValueError(
                    f"La surface de la zone {zone['zone']} ne correspond pas "
                    f"au masque dans {csv_path}."
                )

        annotated = annotate_image(source_image, zones, zone_labels)
        output_path = (
            visualization_directory / csv_path.relative_to(results_directory)
        ).with_suffix(".png")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(output_path), annotated):
            raise OSError(f"Impossible d'enregistrer l'aperçu : {output_path}")
        print(f"{source_path.name} : {len(zones)} zone(s) -> {output_path}")

    return len(csv_paths)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    script_directory = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description=(
            "Dessine les cadres et mesures des zones détectées sur chaque image."
        )
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=script_directory / "images",
        help="Dossier des images sources (par défaut : ./images).",
    )
    parser.add_argument(
        "--results",
        type=Path,
        default=script_directory / "output",
        help="Dossier des CSV de mesures (par défaut : ./output).",
    )
    parser.add_argument(
        "--visualizations",
        type=Path,
        default=script_directory / "visualizations",
        help="Dossier des aperçus créés (par défaut : ./visualizations).",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        run(args.input, args.results, args.visualizations)
    except (OSError, ValueError) as error:
        raise SystemExit(f"Erreur : {error}") from error
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
