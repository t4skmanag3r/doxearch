from typing import Optional

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from doxearch_gui.context import AppContext
from doxearch_gui.workers.model_download_worker import ModelDownloadWorker


class ModelsTab(QWidget):
    """Models tab: browse, fetch, and download spaCy language models."""

    def __init__(self, context: AppContext, parent=None):
        super().__init__(parent)
        self.context = context
        self.model_download_worker: Optional[ModelDownloadWorker] = None

        layout = QVBoxLayout(self)

        # Info section
        info_label = QLabel(
            "Manage spaCy language models used for document processing. "
            "Models are required for indexing and searching documents."
        )
        info_label.setWordWrap(True)
        info_label.setStyleSheet("color: #666; margin-bottom: 10px;")
        layout.addWidget(info_label)

        # Models directory info
        models_dir_layout = QHBoxLayout()
        models_dir_layout.addWidget(QLabel("Models Directory:"))
        self.models_dir_label = QLabel()
        self.models_dir_label.setStyleSheet("font-family: monospace;")
        models_dir_layout.addWidget(self.models_dir_label)

        models_dir_layout.addStretch()
        layout.addLayout(models_dir_layout)

        # Action buttons layout
        buttons_layout = QHBoxLayout()

        # Fetch button
        self.fetch_models_button = QPushButton("Fetch Models")
        self.fetch_models_button.clicked.connect(self.fetch_models)
        buttons_layout.addWidget(self.fetch_models_button)

        # Refresh button
        refresh_button = QPushButton("Refresh")
        refresh_button.clicked.connect(self.load_models_info)
        buttons_layout.addWidget(refresh_button)

        buttons_layout.addStretch()

        # Storage info
        self.storage_label = QLabel("Total storage used: Calculating...")
        buttons_layout.addWidget(self.storage_label)

        layout.addLayout(buttons_layout)

        # Models table
        self.models_table = QTableWidget()
        self.models_table.setColumnCount(6)
        self.models_table.setHorizontalHeaderLabels(
            ["Model Name", "Language", "Version", "Size (MB)", "Status", "Description"]
        )
        for col in range(5):
            self.models_table.horizontalHeader().setSectionResizeMode(
                col, QHeaderView.ResizeMode.ResizeToContents
            )
        self.models_table.horizontalHeader().setSectionResizeMode(
            5, QHeaderView.ResizeMode.Stretch
        )
        self.models_table.setSelectionBehavior(
            QTableWidget.SelectionBehavior.SelectRows
        )
        self.models_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        layout.addWidget(self.models_table)

        # Action buttons
        button_layout = QHBoxLayout()

        self.download_model_button = QPushButton("Download Selected")
        self.download_model_button.clicked.connect(self.download_selected_model)
        button_layout.addWidget(self.download_model_button)

        button_layout.addStretch()
        layout.addLayout(button_layout)

        # Progress section
        self.model_progress_label = QLabel()
        self.model_progress_label.setVisible(False)
        layout.addWidget(self.model_progress_label)

        self.model_progress_bar = QProgressBar()
        self.model_progress_bar.setVisible(False)
        layout.addWidget(self.model_progress_bar)

        # Load models info
        self.load_models_info()

    def fetch_models(self):
        """Fetch available models from spaCy compatibility.json."""
        self.fetch_models_button.setEnabled(False)
        self.fetch_models_button.setText("Fetching...")

        try:
            # Fetch models
            model_manager = self.context.model_manager
            model_manager.MODEL_URLS = model_manager.fetch_available_models()

            # Refresh the table with newly fetched models
            self.load_models_info()

            models_count = len(model_manager.MODEL_URLS)
            QMessageBox.information(
                self,
                "Fetch Complete",
                f"Successfully fetched {models_count} available models from spaCy.",
            )
        except Exception as e:
            QMessageBox.critical(
                self,
                "Fetch Error",
                f"Failed to fetch available models:\n{str(e)}",
            )
        finally:
            self.fetch_models_button.setEnabled(True)
            self.fetch_models_button.setText("Fetch Available Models")

    def load_models_info(self):
        """Load and display information about available models."""
        model_manager = self.context.model_manager

        # Update models directory label
        self.models_dir_label.setText(str(model_manager.models_dir))

        # Calculate and display storage usage (only downloaded models)
        try:
            total_size = model_manager.get_models_directory_size()
            size_mb = total_size / (1024 * 1024)
            self.storage_label.setText(f"Downloaded models storage: {size_mb:.2f} MB")
        except Exception as e:
            self.storage_label.setText(f"Downloaded models storage: Error - {str(e)}")

        # Get all models info
        models_info = model_manager.get_all_models_info()

        # Disable sorting while populating
        self.models_table.setSortingEnabled(False)

        # Populate table
        self.models_table.setRowCount(len(models_info))

        for row, model_info in enumerate(models_info):
            # Model name
            name_item = QTableWidgetItem(model_info["name"])
            self.models_table.setItem(row, 0, name_item)

            # Language
            lang_item = QTableWidgetItem(model_info["language"])
            self.models_table.setItem(row, 1, lang_item)

            # Version
            version_item = QTableWidgetItem(model_info["version"])
            self.models_table.setItem(row, 2, version_item)

            # Size
            size_item = QTableWidgetItem(f"{model_info['size_mb']:.1f}")
            size_item.setTextAlignment(
                Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
            )
            self.models_table.setItem(row, 3, size_item)

            # Status with location
            location = model_info.get("location", "")
            if location:
                status = f"✓ Available ({location})"
                status_item = QTableWidgetItem(status)
                status_item.setForeground(Qt.GlobalColor.darkGreen)
            else:
                status_item = QTableWidgetItem("Not installed")
            self.models_table.setItem(row, 4, status_item)

            # Description
            desc_item = QTableWidgetItem(model_info["description"])
            self.models_table.setItem(row, 5, desc_item)

        # Re-enable sorting after populating
        self.models_table.setSortingEnabled(True)

    def download_selected_model(self):
        """Download the selected model."""
        model_manager = self.context.model_manager

        selected_row = self.models_table.currentRow()
        if selected_row < 0:
            QMessageBox.warning(
                self, "No Selection", "Please select a model to download."
            )
            return

        model_name = self.models_table.item(selected_row, 0).text()

        # Check if already in downloads directory
        if model_manager.is_model_in_downloads(model_name):
            QMessageBox.information(
                self,
                "Already Downloaded",
                f"Model '{model_name}' is already in the downloads directory.",
            )
            return

        # Check if available from other sources
        if model_manager.is_model_installed(model_name):
            model_info = model_manager.get_model_info(model_name)
            location = (
                model_info.get("location", "unknown") if model_info else "unknown"
            )

            reply = QMessageBox.question(
                self,
                "Model Already Available",
                f"Model '{model_name}' is already available from: {location}\n\n"
                f"Do you still want to download it to the downloads directory?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )

            if reply == QMessageBox.StandardButton.No:
                return

        # Get model info for confirmation
        model_info = model_manager.get_model_info(model_name)
        reply = QMessageBox.question(
            self,
            "Confirm Download",
            f"Download model '{model_name}'?\n\n"
            f"Language: {model_info['language']}\n"
            f"Version: {model_info['version']}\n"
            f"Size: ~{model_info['size_mb']} MB",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        )

        if reply == QMessageBox.StandardButton.No:
            return

        # Show progress widgets
        self.model_progress_label.setVisible(True)
        self.model_progress_bar.setVisible(True)
        self.model_progress_bar.setRange(0, 100)

        # Start download in worker thread
        self.model_download_worker = ModelDownloadWorker(model_manager, model_name)
        self.model_download_worker.progress.connect(self.on_model_download_progress)
        self.model_download_worker.finished.connect(self.on_model_download_finished)
        self.model_download_worker.error.connect(self.on_model_download_error)
        self.model_download_worker.start()

    def on_model_download_progress(self, downloaded: int, total: int, message: str):
        """Handle model download progress updates."""
        self.model_progress_label.setText(message)

        if total > 0:
            progress = int((downloaded / total) * 100)
            self.model_progress_bar.setValue(progress)

    def on_model_download_finished(self, model_name: str, message: str):
        """Handle model download completion."""
        self.download_model_button.setEnabled(True)
        self.model_progress_label.setVisible(False)
        self.model_progress_bar.setVisible(False)

        QMessageBox.information(
            self,
            "Download Complete",
            message,
        )

        # Refresh models table
        self.load_models_info()

        # Notify other tabs (e.g. the Index tab's model combo) to refresh
        self.context.notify_models_changed()

    def on_model_download_error(self, error_message: str):
        """Handle model download errors."""
        self.download_model_button.setEnabled(True)
        self.model_progress_label.setVisible(False)
        self.model_progress_bar.setVisible(False)

        QMessageBox.critical(
            self,
            "Download Error",
            f"An error occurred while downloading the model:\n{error_message}",
        )
