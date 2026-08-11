from pathlib import Path
from typing import Optional

from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from doxearch.doc_index.sqlite_index.sqlite_index import SQLiteIndex
from doxearch.doxearch import Doxearch
from doxearch.exceptions import DirectoryAlreadyIndexedError
from doxearch.tokenizer.spacy_tokenizer.spacy_tokenizer import SpacyTokenizer
from doxearch.utils.general import get_db_path_for_directory
from doxearch_gui.context import AppContext
from doxearch_gui.workers.index_worker import IndexWorker


class IndexTab(QWidget):
    """Index tab: register/re-index a folder with a chosen model and options."""

    def __init__(self, context: AppContext, parent=None):
        super().__init__(parent)
        self.context = context
        self.index_worker: Optional[IndexWorker] = None

        layout = QVBoxLayout(self)

        # Folder selection
        folder_layout = QHBoxLayout()
        folder_layout.addWidget(QLabel("Folder:"))
        self.folder_input = QLineEdit()
        self.folder_input.setPlaceholderText("Select folder to index...")
        folder_layout.addWidget(self.folder_input)

        browse_button = QPushButton("Browse")
        browse_button.clicked.connect(self.browse_folder)
        folder_layout.addWidget(browse_button)

        layout.addLayout(folder_layout)

        # Model selection
        model_layout = QHBoxLayout()
        model_layout.addWidget(QLabel("Model:"))
        self.model_combo = QComboBox()
        model_layout.addWidget(self.model_combo)
        model_layout.addStretch()
        layout.addLayout(model_layout)
        self._populate_model_combo()

        # Tokenization options
        tokenization_label = QLabel("Tokenization Options:")
        tokenization_label.setStyleSheet("font-weight: bold; margin-top: 10px;")
        layout.addWidget(tokenization_label)

        # Lemmatization checkbox
        self.lemmatization_checkbox = QCheckBox("Enable Lemmatization")
        self.lemmatization_checkbox.setChecked(True)
        self.lemmatization_checkbox.setToolTip(
            "Convert words to their base form (e.g., 'running' → 'run')"
        )
        self.lemmatization_checkbox.stateChanged.connect(
            self.on_tokenization_option_changed
        )
        layout.addWidget(self.lemmatization_checkbox)

        # Stemming checkbox
        self.stemming_checkbox = QCheckBox("Enable Stemming")
        self.stemming_checkbox.setChecked(False)
        self.stemming_checkbox.setToolTip(
            "Apply stemming algorithm to reduce words to their root form"
        )
        self.stemming_checkbox.stateChanged.connect(self.on_tokenization_option_changed)
        layout.addWidget(self.stemming_checkbox)

        # Warning label for XOR constraint
        self.tokenization_warning_label = QLabel()
        self.tokenization_warning_label.setStyleSheet(
            "color: #FF9800; font-style: italic;"
        )
        self.tokenization_warning_label.setWordWrap(True)
        self.tokenization_warning_label.setVisible(False)
        layout.addWidget(self.tokenization_warning_label)

        # Force re-index checkbox
        self.force_checkbox = QCheckBox("Force re-indexing")
        layout.addWidget(self.force_checkbox)

        # Index button
        self.index_button = QPushButton("Start Indexing")
        self.index_button.clicked.connect(self.start_indexing)
        layout.addWidget(self.index_button)

        # Progress bar
        self.progress_bar = QProgressBar()
        self.progress_bar.setVisible(False)
        layout.addWidget(self.progress_bar)

        # Status area
        layout.addWidget(QLabel("Status:"))
        self.index_status_text = QTextEdit()
        self.index_status_text.setReadOnly(True)
        layout.addWidget(self.index_status_text)

        layout.addStretch()

        self.context.models_changed.connect(self.refresh_model_combo)

    def _append_status(self, message: str):
        """Append a line to the status log and keep it scrolled to the bottom."""
        self.index_status_text.append(message)
        scrollbar = self.index_status_text.verticalScrollBar()
        scrollbar.setValue(scrollbar.maximum())

    def _populate_model_combo(self):
        available_models = [
            model_info["name"]
            for model_info in self.context.model_manager.get_all_models_info()
            if self.context.model_manager.is_model_available(model_info["name"])
        ]
        if available_models:
            self.model_combo.addItems(available_models)
        else:
            self.model_combo.addItem("No models available")
            self.model_combo.setEnabled(False)

    def on_tokenization_option_changed(self):
        """Handle changes to tokenization options (enforce XOR constraint)."""
        lemmatization_enabled = self.lemmatization_checkbox.isChecked()
        stemming_enabled = self.stemming_checkbox.isChecked()

        # If both are checked, show warning and uncheck the other one
        if lemmatization_enabled and stemming_enabled:
            # Determine which one was just checked
            sender = self.sender()
            if sender == self.lemmatization_checkbox:
                # Lemmatization was just checked, uncheck stemming
                self.stemming_checkbox.blockSignals(True)
                self.stemming_checkbox.setChecked(False)
                self.stemming_checkbox.blockSignals(False)
                self.tokenization_warning_label.setText(
                    "⚠ Lemmatization and stemming are mutually exclusive. Stemming has been disabled."
                )
            else:
                # Stemming was just checked, uncheck lemmatization
                self.lemmatization_checkbox.blockSignals(True)
                self.lemmatization_checkbox.setChecked(False)
                self.lemmatization_checkbox.blockSignals(False)
                self.tokenization_warning_label.setText(
                    "⚠ Lemmatization and stemming are mutually exclusive. Lemmatization has been disabled."
                )
            self.tokenization_warning_label.setVisible(True)
        else:
            self.tokenization_warning_label.setVisible(False)

    def browse_folder(self):
        """Open folder browser dialog."""
        folder = QFileDialog.getExistingDirectory(
            self, "Select Folder to Index", str(Path.home())
        )

        if folder:
            self.folder_input.setText(folder)

    def start_indexing(self):
        """Start the indexing process."""
        folder_path = self.folder_input.text().strip()

        if not folder_path:
            QMessageBox.warning(
                self, "No Folder Selected", "Please select a folder to index."
            )
            return

        folder = Path(folder_path)

        if not folder.exists() or not folder.is_dir():
            QMessageBox.warning(
                self,
                "Invalid Folder",
                "The selected folder does not exist or is not a directory.",
            )
            return

        model = self.model_combo.currentText()
        force = self.force_checkbox.isChecked()
        lemmatization_enabled = self.lemmatization_checkbox.isChecked()
        stemming_enabled = self.stemming_checkbox.isChecked()

        # Validate tokenization options
        if lemmatization_enabled and stemming_enabled:
            QMessageBox.warning(
                self,
                "Invalid Configuration",
                "Lemmatization and stemming cannot be enabled at the same time. Please choose one or neither.",
            )
            return

        self.index_status_text.clear()

        context_manager = self.context.context_manager
        app_data_dir = self.context.app_data_dir

        # Prepare database path
        folder_str = str(folder.resolve())
        indexes_dir = app_data_dir / "indexes"
        indexes_dir.mkdir(parents=True, exist_ok=True)
        db_path = get_db_path_for_directory(folder_str, app_data_dir)

        # Check if directory is already indexed
        existing_dir_info = None
        try:
            context_manager.add_indexed_directory(
                folder_str,
                str(db_path),
                model,
                model_version=None,
                lemmatization_enabled=lemmatization_enabled,
                stemming_enabled=stemming_enabled,
            )
            self._append_status(f"✓ Registered directory: {folder_str}")
            self._append_status(f"  - Model: {model}")
            self._append_status(
                f"  - Lemmatization: {'Enabled' if lemmatization_enabled else 'Disabled'}"
            )
            self._append_status(
                f"  - Stemming: {'Enabled' if stemming_enabled else 'Disabled'}"
            )
        except DirectoryAlreadyIndexedError:
            existing_dir_info = context_manager.get_directory_info(folder_str)

            if force:
                # Force re-indexing: wipe and rebuild with new settings
                try:
                    self._append_status(
                        f"🔄 Force re-indexing enabled - wiping existing index..."
                    )

                    # Remove the directory from context manager
                    context_manager.remove_indexed_directory(folder_str)

                    # Clear the data if the database exists
                    if db_path.exists():
                        temp_index = SQLiteIndex(str(db_path))
                        temp_index.clear_all_data()
                        temp_index.close()

                    # Re-register the directory with new settings
                    context_manager.add_indexed_directory(
                        folder_str,
                        str(db_path),
                        model,
                        model_version=None,
                        lemmatization_enabled=lemmatization_enabled,
                        stemming_enabled=stemming_enabled,
                    )
                    self._append_status(
                        f"✓ Re-registered directory with new settings"
                    )
                    self._append_status(f"  - Model: {model}")
                    self._append_status(
                        f"  - Lemmatization: {'Enabled' if lemmatization_enabled else 'Disabled'}"
                    )
                    self._append_status(
                        f"  - Stemming: {'Enabled' if stemming_enabled else 'Disabled'}"
                    )
                except Exception as e:
                    self._append_status(f"✗ Error wiping index: {e}")
                    QMessageBox.critical(
                        self,
                        "Error",
                        f"Failed to wipe existing index:\n{e}",
                    )
                    return
            else:
                # Normal re-indexing: update with existing settings (don't modify context record)
                self._append_status(
                    f"⚠ Directory already indexed - updating index with existing settings..."
                )
                self._append_status(
                    f"  - Model: {existing_dir_info['tokenizer_model_name']}"
                )
                self._append_status(
                    f"  - Lemmatization: {'Enabled' if existing_dir_info.get('lemmatization_enabled', True) else 'Disabled'}"
                )
                self._append_status(
                    f"  - Stemming: {'Enabled' if existing_dir_info.get('stemming_enabled', False) else 'Disabled'}"
                )
                self._append_status(
                    f"💡 Tip: Check 'Force re-indexing' to rebuild with new settings"
                )

                # Use existing settings for indexing (don't change context record)
                model = existing_dir_info["tokenizer_model_name"]
                lemmatization_enabled = existing_dir_info.get(
                    "lemmatization_enabled", True
                )
                stemming_enabled = existing_dir_info.get("stemming_enabled", False)
                db_path = Path(existing_dir_info["db_path"])

        # Create Doxearch instance
        index = SQLiteIndex(db_path=str(db_path))

        # Get model path from model manager
        model_path = None
        if self.context.model_manager.is_model_in_downloads(model):
            model_path = str(self.context.model_manager.models_dir / model)

        tokenizer = SpacyTokenizer(
            model=model,
            use_lemmatization=lemmatization_enabled,
            use_stemming=stemming_enabled,
            disable=["parser", "ner"],
            model_path=model_path,
        )
        doxearch = Doxearch(folder, index, tokenizer)

        # Disable UI during indexing
        self.index_button.setEnabled(False)
        self.progress_bar.setVisible(True)
        self.progress_bar.setRange(0, 0)  # Indeterminate progress

        # Start indexing in worker thread
        self.index_worker = IndexWorker(doxearch)
        self.index_worker.progress.connect(self.on_index_progress)
        self.index_worker.finished.connect(self.on_index_finished)
        self.index_worker.error.connect(self.on_index_error)
        self.index_worker.start()

    def on_index_progress(self, processed: int, total: int, message: str):
        """Handle indexing progress updates."""
        self._append_status(message)

        if total > 0:
            if self.progress_bar.maximum() != total:
                self.progress_bar.setRange(0, total)
            self.progress_bar.setValue(processed)
        else:
            self.progress_bar.setRange(0, 0)  # Indeterminate progress

    def on_index_finished(self, doc_count: int):
        """Handle indexing completion."""
        self.index_button.setEnabled(True)
        self.progress_bar.setVisible(False)

        self._append_status(f"✓ Indexing completed!")
        self._append_status(f"✓ Total documents indexed: {doc_count}")

        # Refresh active directory and directories list across the app
        self.context.notify_indexing_finished()

        QMessageBox.information(
            self, "Indexing Complete", f"Successfully indexed {doc_count} documents."
        )

    def on_index_error(self, error_message: str):
        """Handle indexing errors."""
        self.index_button.setEnabled(True)
        self.progress_bar.setVisible(False)

        self._append_status(f"✗ Error: {error_message}")

        QMessageBox.critical(
            self,
            "Indexing Error",
            f"An error occurred during indexing:\n{error_message}",
        )

    def refresh_model_combo(self):
        """Refresh the model combo box with currently available models."""
        current_selection = self.model_combo.currentText()

        self.model_combo.clear()

        available_models = [
            model_info["name"]
            for model_info in self.context.model_manager.get_all_models_info()
            if self.context.model_manager.is_model_available(model_info["name"])
        ]

        if available_models:
            self.model_combo.addItems(available_models)
            self.model_combo.setEnabled(True)

            # Try to restore previous selection if it's still available
            if current_selection in available_models:
                self.model_combo.setCurrentText(current_selection)
        else:
            self.model_combo.addItem("No models available")
            self.model_combo.setEnabled(False)
