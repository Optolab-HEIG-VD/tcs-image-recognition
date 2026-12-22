"""Interface Qt pour analyser un dossier d'images et visualiser les zones."""

from __future__ import annotations

import csv
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from PySide6.QtCore import QEvent, QThread, Signal, Qt
from PySide6.QtGui import QPixmap, QWheelEvent
from PySide6.QtWidgets import (
    QApplication,
    QAbstractItemView,
    QFileDialog,
    QGridLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QHBoxLayout,
    QPushButton,
    QScrollArea,
    QTableWidget,
    QTableWidgetItem,
    QToolButton,
    QVBoxLayout,
    QWidget,
)


def read_zone_measurements(
    csv_path: Path,
) -> list[tuple[str, str, str, str]]:
    """Lit les champs nécessaires au tableau des mesures de zones."""
    required_columns = {
        "zone",
        "area_pixels",
        "mean_intensity",
        "x",
        "y",
    }
    measurements = []
    with csv_path.open("r", newline="", encoding="utf-8-sig") as csv_file:
        reader = csv.DictReader(csv_file)
        missing_columns = required_columns - set(reader.fieldnames or [])
        if missing_columns:
            missing = ", ".join(sorted(missing_columns))
            raise ValueError(f"Colonnes manquantes dans {csv_path} : {missing}")

        for row_number, row in enumerate(reader, start=2):
            try:
                zone = str(int(row["zone"]))
                area = str(int(row["area_pixels"]))
                intensity = f"{float(row['mean_intensity']):.2f}"
                position = f"{int(row['x'])}, {int(row['y'])}"
            except (TypeError, ValueError) as error:
                raise ValueError(
                    f"Mesure invalide à la ligne {row_number} de {csv_path}"
                ) from error
            measurements.append((zone, area, intensity, position))
    return measurements


class ZoomableImagePreview(QScrollArea):
    """Affiche une image ajustée au panneau et explorable avec la molette."""

    def __init__(self, placeholder: str = " ") -> None:
        super().__init__()
        self.original_pixmap = QPixmap()
        self.fit_scale = 1.0
        self.zoom_factor = 1.0
        self.setWidgetResizable(False)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setMinimumSize(300, 240)
        self.setStyleSheet("QScrollArea { background-color: #202020; }")

        self.image_label = QLabel(placeholder)
        self.image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.image_label.setMinimumSize(300, 240)
        self.image_label.setStyleSheet(
            "QLabel { background-color: #202020; color: #dddddd; }"
        )
        self.image_label.setToolTip(
            "Utilisez la molette pour zoomer ou dézoomer."
        )
        self.image_label.installEventFilter(self)
        self.viewport().installEventFilter(self)
        self.setWidget(self.image_label)

    def set_image(self, image_path: Path) -> None:
        self.original_pixmap = QPixmap(str(image_path))
        if self.original_pixmap.isNull():
            self.original_pixmap = QPixmap()
            self.image_label.setPixmap(QPixmap())
            self.image_label.setText(f"Impossible d'afficher l'image :\n{image_path}")
            self.image_label.setMinimumSize(300, 240)
            self.image_label.setMaximumSize(16777215, 16777215)
            return

        self.zoom_factor = 1.0
        self.image_label.setText("")
        self.image_label.setToolTip(
            f"{image_path}\nMolette : zoomer/dézoomer. "
            "Barres de défilement : explorer l'image."
        )
        self.update_fit_scale()

    def update_fit_scale(self) -> None:
        if self.original_pixmap.isNull():
            return

        viewport_size = self.viewport().size()
        self.fit_scale = min(
            viewport_size.width() / self.original_pixmap.width(),
            viewport_size.height() / self.original_pixmap.height(),
        )
        self.fit_scale = max(self.fit_scale, 0.01)
        self.update_display()

    def update_display(self) -> None:
        if self.original_pixmap.isNull():
            return

        scale = self.fit_scale * self.zoom_factor
        target_width = max(1, round(self.original_pixmap.width() * scale))
        target_height = max(1, round(self.original_pixmap.height() * scale))
        scaled_pixmap = self.original_pixmap.scaled(
            target_width,
            target_height,
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self.image_label.setPixmap(scaled_pixmap)
        self.image_label.setFixedSize(scaled_pixmap.size())

    def eventFilter(self, watched, event) -> bool:
        if (
            event.type() == QEvent.Type.Wheel
            and isinstance(event, QWheelEvent)
            and watched in (self.image_label, self.viewport())
        ):
            self.zoom_at(watched, event)
            return True
        return super().eventFilter(watched, event)

    def zoom_at(self, watched, event: QWheelEvent) -> None:
        if self.original_pixmap.isNull():
            return

        delta = event.angleDelta().y()
        if delta == 0:
            return

        if watched is self.image_label:
            cursor = self.image_label.mapTo(
                self.viewport(), event.position().toPoint()
            )
        else:
            cursor = event.position().toPoint()

        old_scale = self.fit_scale * self.zoom_factor
        old_offset_x = max(
            0, (self.viewport().width() - self.image_label.width()) // 2
        )
        old_offset_y = max(
            0, (self.viewport().height() - self.image_label.height()) // 2
        )
        image_x = (
            self.horizontalScrollBar().value() + cursor.x() - old_offset_x
        ) / old_scale
        image_y = (
            self.verticalScrollBar().value() + cursor.y() - old_offset_y
        ) / old_scale
        image_x = min(max(image_x, 0), self.original_pixmap.width())
        image_y = min(max(image_y, 0), self.original_pixmap.height())

        self.zoom_factor = min(
            16.0,
            max(0.25, self.zoom_factor * (1.2 ** (delta / 120))),
        )
        self.update_display()

        new_scale = self.fit_scale * self.zoom_factor
        new_offset_x = max(
            0, (self.viewport().width() - self.image_label.width()) // 2
        )
        new_offset_y = max(
            0, (self.viewport().height() - self.image_label.height()) // 2
        )
        self.horizontalScrollBar().setValue(
            round(image_x * new_scale + new_offset_x - cursor.x())
        )
        self.verticalScrollBar().setValue(
            round(image_y * new_scale + new_offset_y - cursor.y())
        )

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self.update_fit_scale()


class RecognitionWorker(QThread):
    """Lance la détection et la visualisation sans bloquer la fenêtre Qt."""

    succeeded = Signal(object)
    failed = Signal(str)

    def __init__(self, input_directory: Path, output_directory: Path) -> None:
        super().__init__()
        self.input_directory = input_directory
        self.output_directory = output_directory

    def run(self) -> None:
        script_directory = Path(__file__).resolve().parent
        try:
            with tempfile.TemporaryDirectory(
                prefix="reconnaissance-images-"
            ) as temporary_directory:
                temporary_root = Path(temporary_directory)
                results_directory = temporary_root / "output"
                generated_visualizations = temporary_root / "visualizations"
                command = [
                    sys.executable,
                    str(script_directory / "run_all.py"),
                    "--input",
                    str(self.input_directory),
                    "--output",
                    str(results_directory),
                    "--visualizations",
                    str(generated_visualizations),
                ]
                result = subprocess.run(
                    command,
                    cwd=script_directory,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                if result.returncode != 0:
                    details = (result.stderr or result.stdout).strip()
                    self.failed.emit(
                        details
                        or f"Le traitement a échoué (code {result.returncode})."
                    )
                    return

                preview_files = sorted(generated_visualizations.rglob("*.png"))
                source_files = [
                    path
                    for path in self.input_directory.rglob("*")
                    if path.is_file()
                    and path.suffix.lower()
                    in {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff"}
                ]
                source_files_by_key: dict[tuple[str, str], list[Path]] = {}
                for source_path in source_files:
                    relative_source = source_path.relative_to(self.input_directory)
                    key = (
                        relative_source.parent.as_posix().casefold(),
                        relative_source.stem.casefold(),
                    )
                    source_files_by_key.setdefault(key, []).append(source_path)

                preview_pairs: list[
                    tuple[str, str, list[tuple[str, str, str, str]]]
                ] = []
                for preview_path in preview_files:
                    relative_preview = preview_path.relative_to(
                        generated_visualizations
                    )
                    key = (
                        relative_preview.parent.as_posix().casefold(),
                        relative_preview.stem.casefold(),
                    )
                    matching_sources = source_files_by_key.get(key, [])
                    if len(matching_sources) != 1:
                        self.failed.emit(
                            "Impossible d'associer la visualisation à une image "
                            f"source unique : {relative_preview}"
                        )
                        return

                    csv_path = results_directory / relative_preview.with_suffix(
                        ".csv"
                    )
                    measurements = read_zone_measurements(csv_path)
                    output_path = self.output_directory / relative_preview
                    output_path.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(preview_path, output_path)
                    preview_pairs.append(
                        (
                            str(matching_sources[0]),
                            str(output_path),
                            measurements,
                        )
                    )

        except (OSError, ValueError) as error:
            self.failed.emit(f"Impossible d'exécuter le traitement : {error}")
            return

        self.succeeded.emit(preview_pairs)


class RecognitionWindow(QMainWindow):
    """Fenêtre avec un sélecteur de dossier d'entrée et un de sortie."""

    def __init__(self) -> None:
        super().__init__()
        script_directory = Path(__file__).resolve().parent
        self.default_input_directory = script_directory / "images"
        self.default_output_directory = script_directory / "visualizations"
        self.setWindowTitle("Reconnaissance de zones lumineuses")
        self.resize(1000, 750)
        self.setMinimumSize(760, 550)
        self.worker: RecognitionWorker | None = None
        self.preview_pairs: list[
            tuple[Path, Path, list[tuple[str, str, str, str]]]
        ] = []
        self.preview_index = -1

        self.input_edit = QLineEdit()
        self.input_edit.setText(str(self.default_input_directory))
        self.input_edit.setPlaceholderText("Choisissez le dossier contenant les images")
        input_button = QPushButton("Parcourir…")
        input_button.clicked.connect(self.choose_input_directory)

        self.output_edit = QLineEdit()
        self.output_edit.setText(str(self.default_output_directory))
        self.output_edit.setPlaceholderText(
            "Choisissez le dossier où enregistrer les visualisations"
        )
        output_button = QPushButton("Parcourir…")
        output_button.clicked.connect(self.choose_output_directory)

        self.run_button = QPushButton("Lancer la reconnaissance et la visualisation")
        self.run_button.clicked.connect(self.start_processing)
        self.status_label = QLabel(
            "Les dossiers par défaut sont « images » et « visualizations »."
        )
        self.status_label.setWordWrap(True)

        self.source_caption = QLabel("Image originale")
        self.source_caption.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.result_caption = QLabel("Image avec les zones")
        self.result_caption.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.source_preview = self.create_preview_label()
        self.result_preview = self.create_preview_label(
            "Les résultats apparaîtront ici après le traitement."
        )
        self.previous_button = QPushButton("Précédente")
        self.previous_button.clicked.connect(self.show_previous_preview)
        self.previous_button.setEnabled(False)
        self.preview_position_label = QLabel("Aucune image")
        self.preview_position_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.next_button = QPushButton("Suivante")
        self.next_button.clicked.connect(self.show_next_preview)
        self.next_button.setEnabled(False)
        self.zones_toggle = QToolButton()
        self.zones_toggle.setText("Zones détectées")
        self.zones_toggle.setCheckable(True)
        self.zones_toggle.setArrowType(Qt.ArrowType.RightArrow)
        self.zones_toggle.toggled.connect(self.toggle_zone_table)
        self.zones_table = QTableWidget(0, 4)
        self.zones_table.setHorizontalHeaderLabels(
            ["Zone", "Surface (pixels)", "Intensité moyenne", "Position (x, y)"]
        )
        self.zones_table.setEditTriggers(
            QAbstractItemView.EditTrigger.NoEditTriggers
        )
        self.zones_table.setSelectionBehavior(
            QAbstractItemView.SelectionBehavior.SelectRows
        )
        self.zones_table.setAlternatingRowColors(True)
        self.zones_table.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.Stretch
        )
        self.zones_table.setMaximumHeight(170)
        self.zones_table.hide()

        layout = QGridLayout()
        layout.addWidget(QLabel("Dossier d'entrée :"), 0, 0)
        layout.addWidget(self.input_edit, 0, 1)
        layout.addWidget(input_button, 0, 2)
        layout.addWidget(QLabel("Dossier de sortie :"), 1, 0)
        layout.addWidget(self.output_edit, 1, 1)
        layout.addWidget(output_button, 1, 2)
        layout.addWidget(self.run_button, 2, 0, 1, 3)
        layout.addWidget(self.status_label, 3, 0, 1, 3)
        layout.setColumnStretch(1, 1)

        preview_navigation = QGridLayout()
        preview_navigation.addWidget(self.previous_button, 0, 0)
        preview_navigation.addWidget(self.preview_position_label, 0, 1)
        preview_navigation.addWidget(self.next_button, 0, 2)
        preview_navigation.setColumnStretch(1, 1)

        content_layout = QVBoxLayout()
        content_layout.addLayout(layout)
        preview_layout = QHBoxLayout()
        source_column = QVBoxLayout()
        source_column.addWidget(self.source_caption)
        source_column.addWidget(self.source_preview, 1)
        result_column = QVBoxLayout()
        result_column.addWidget(self.result_caption)
        result_column.addWidget(self.result_preview, 1)
        preview_layout.addLayout(source_column)
        preview_layout.addLayout(result_column)
        content_layout.addLayout(preview_layout, 1)
        content_layout.addLayout(preview_navigation)
        content_layout.addWidget(self.zones_toggle)
        content_layout.addWidget(self.zones_table)

        central_widget = QWidget()
        central_widget.setLayout(content_layout)
        self.setCentralWidget(central_widget)

    @staticmethod
    def create_preview_label(
        placeholder: str = " ",
    ) -> ZoomableImagePreview:
        return ZoomableImagePreview(placeholder)

    def choose_input_directory(self) -> None:
        selected_path = QFileDialog.getExistingDirectory(
            self,
            "Choisir le dossier contenant les images",
            self.input_edit.text(),
        )
        if not selected_path:
            return

        self.input_edit.setText(selected_path)

    def choose_output_directory(self) -> None:
        selected_path = QFileDialog.getExistingDirectory(
            self,
            "Choisir le dossier de sortie des visualisations",
            self.output_edit.text(),
        )
        if selected_path:
            self.output_edit.setText(selected_path)

    def start_processing(self) -> None:
        input_value = self.input_edit.text().strip()
        output_value = self.output_edit.text().strip()
        input_directory = (
            Path(input_value).expanduser().resolve()
            if input_value
            else self.default_input_directory
        )
        output_directory = (
            Path(output_value).expanduser().resolve()
            if output_value
            else self.default_output_directory
        )
        if not input_directory.is_dir():
            QMessageBox.warning(
                self,
                "Dossier d'entrée introuvable",
                f"Le dossier n'existe pas :\n{input_directory}",
            )
            return
        if not output_directory.is_dir():
            try:
                output_directory.mkdir(parents=True, exist_ok=True)
            except OSError as error:
                QMessageBox.critical(
                    self,
                    "Création du dossier impossible",
                    f"Impossible de créer le dossier de sortie :\n"
                    f"{output_directory}\n\n{error}",
                )
                return
        if input_directory == output_directory or input_directory in output_directory.parents:
            QMessageBox.warning(
                self,
                "Dossiers incompatibles",
                "Le dossier de sortie ne peut pas être identique au dossier "
                "d'entrée ni se trouver à l'intérieur de celui-ci.",
            )
            return

        self.run_button.setEnabled(False)
        self.status_label.setText("Détection et création des visualisations en cours…")
        self.worker = RecognitionWorker(input_directory, output_directory)
        self.worker.succeeded.connect(self.processing_succeeded)
        self.worker.failed.connect(self.processing_failed)
        self.worker.finished.connect(self.processing_finished)
        self.worker.start()

    def processing_succeeded(
        self,
        preview_pairs: list[
            tuple[str, str, list[tuple[str, str, str, str]]]
        ],
    ) -> None:
        self.preview_pairs = [
            (Path(source_path), Path(preview_path), measurements)
            for source_path, preview_path, measurements in preview_pairs
        ]
        if not self.preview_pairs:
            self.status_label.setText(
                "Traitement terminé, mais aucune image de visualisation n'a été trouvée."
            )
            QMessageBox.warning(
                self,
                "Aucun aperçu",
                "Le traitement est terminé, mais aucun fichier PNG de visualisation "
                "n'a été trouvé dans le dossier de sortie.",
            )
            return

        self.preview_index = 0
        self.zones_toggle.setChecked(True)
        self.show_current_preview()
        message = (
            f"Traitement terminé pour {len(self.preview_pairs)} image(s).\n"
            f"Visualisations enregistrées dans :\n"
            f"{self.output_edit.text().strip() or self.default_output_directory}"
        )
        self.status_label.setText(message)

    def show_current_preview(self) -> None:
        if not 0 <= self.preview_index < len(self.preview_pairs):
            return

        source_path, preview_path, measurements = self.preview_pairs[
            self.preview_index
        ]
        self.source_preview.set_image(source_path)
        self.result_preview.set_image(preview_path)
        self.zones_table.setRowCount(len(measurements))
        for row_index, values in enumerate(measurements):
            for column_index, value in enumerate(values):
                self.zones_table.setItem(
                    row_index, column_index, QTableWidgetItem(value)
                )
        self.source_caption.setText(f"Originale — {source_path.name}")
        self.result_caption.setText(f"Avec zones — {preview_path.name}")
        self.preview_position_label.setText(
            f"{self.preview_index + 1} / {len(self.preview_pairs)}"
        )
        self.previous_button.setEnabled(self.preview_index > 0)
        self.next_button.setEnabled(
            self.preview_index < len(self.preview_pairs) - 1
        )

    def toggle_zone_table(self, expanded: bool) -> None:
        self.zones_table.setVisible(expanded)
        self.zones_toggle.setArrowType(
            Qt.ArrowType.DownArrow if expanded else Qt.ArrowType.RightArrow
        )

    def show_previous_preview(self) -> None:
        if self.preview_index > 0:
            self.preview_index -= 1
            self.show_current_preview()

    def show_next_preview(self) -> None:
        if self.preview_index < len(self.preview_pairs) - 1:
            self.preview_index += 1
            self.show_current_preview()

    def processing_failed(self, error: str) -> None:
        self.status_label.setText("Le traitement a échoué.")
        QMessageBox.critical(self, "Erreur de traitement", error)

    def processing_finished(self) -> None:
        self.run_button.setEnabled(True)
        self.worker = None


def main() -> int:
    """Démarre la fenêtre Qt."""
    application = QApplication(sys.argv)
    window = RecognitionWindow()
    window.show()
    return application.exec()


if __name__ == "__main__":
    raise SystemExit(main())
