import platform
import subprocess
from pathlib import Path

from PyQt6.QtCore import Qt
from PyQt6.QtGui import QFont
from PyQt6.QtWidgets import (
    QHBoxLayout,
    QHeaderView,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from doxearch.exceptions import DirectoryNotFoundError
from doxearch.utils.app_dir import get_app_data_dir
from doxearch_gui.context import AppContext

COLUMN_HEADERS = [
    "Status",
    "Directory",
    "Model",
    "Version",
    "Lemmatization",
    "Stemming",
    "Database",
]


class DirectoriesTab(QWidget):
    """Directories tab: manage indexed directories and which one is active."""

    def __init__(self, context: AppContext, parent=None):
        super().__init__(parent)
        self.context = context

        layout = QVBoxLayout(self)

        # Refresh button
        refresh_button = QPushButton("Refresh")
        refresh_button.clicked.connect(self.load_directories)
        layout.addWidget(refresh_button)

        # Directories table
        self.directories_table = QTableWidget()
        self.directories_table.setColumnCount(len(COLUMN_HEADERS))
        self.directories_table.setHorizontalHeaderLabels(COLUMN_HEADERS)
        self.directories_table.horizontalHeader().setSectionResizeMode(
            1, QHeaderView.ResizeMode.Stretch
        )
        for col in (0, 2, 3, 4, 5, 6):
            self.directories_table.horizontalHeader().setSectionResizeMode(
                col, QHeaderView.ResizeMode.ResizeToContents
            )
        layout.addWidget(self.directories_table)

        # Action buttons
        button_layout = QHBoxLayout()

        set_active_button = QPushButton("Set Active")
        set_active_button.clicked.connect(self.set_active_directory)
        button_layout.addWidget(set_active_button)

        remove_button = QPushButton("Remove")
        remove_button.clicked.connect(self.remove_directory)
        button_layout.addWidget(remove_button)

        button_layout.addStretch()

        open_app_dir_button = QPushButton("Open App Directory")
        open_app_dir_button.clicked.connect(self.open_app_directory)
        button_layout.addWidget(open_app_dir_button)

        layout.addLayout(button_layout)

        self.load_directories()

        self.context.directories_changed.connect(self.load_directories)

    def load_directories(self):
        """Load and display all indexed directories."""
        directories = self.context.context_manager.get_all_directories()

        self.directories_table.setRowCount(len(directories))

        for row, directory in enumerate(directories):
            # Status
            status = "✓ Active" if directory["is_active"] else "Inactive"
            status_item = QTableWidgetItem(status)
            if directory["is_active"]:
                font = QFont()
                font.setBold(True)
                status_item.setFont(font)
            self.directories_table.setItem(row, 0, status_item)

            # Directory path
            self.directories_table.setItem(
                row, 1, QTableWidgetItem(directory["directory_path"])
            )

            # Model name
            self.directories_table.setItem(
                row, 2, QTableWidgetItem(directory["tokenizer_model_name"])
            )

            # Model version
            version = directory["tokenizer_model_version"] or "N/A"
            self.directories_table.setItem(row, 3, QTableWidgetItem(version))

            # Lemmatization status
            lemmatization_enabled = directory.get("lemmatization_enabled", True)
            lemmatization_text = "✓ Enabled" if lemmatization_enabled else "Disabled"
            lemmatization_item = QTableWidgetItem(lemmatization_text)
            lemmatization_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            self.directories_table.setItem(row, 4, lemmatization_item)

            # Stemming status
            stemming_enabled = directory.get("stemming_enabled", False)
            stemming_text = "✓ Enabled" if stemming_enabled else "Disabled"
            stemming_item = QTableWidgetItem(stemming_text)
            stemming_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            self.directories_table.setItem(row, 5, stemming_item)

            # Database path
            db_name = Path(directory["db_path"]).name
            self.directories_table.setItem(row, 6, QTableWidgetItem(db_name))

    def set_active_directory(self):
        """Set the selected directory as active."""
        selected_row = self.directories_table.currentRow()

        if selected_row < 0:
            QMessageBox.warning(
                self, "No Selection", "Please select a directory to set as active."
            )
            return

        directory_path = self.directories_table.item(selected_row, 1).text()

        try:
            self.context.set_active_directory(directory_path)

            QMessageBox.information(
                self, "Success", f"Set active directory to:\n{directory_path}"
            )
        except DirectoryNotFoundError as e:
            QMessageBox.critical(self, "Error", f"Directory not found:\n{e}")

    def remove_directory(self):
        """Remove the selected directory from the index."""
        selected_row = self.directories_table.currentRow()

        if selected_row < 0:
            QMessageBox.warning(
                self, "No Selection", "Please select a directory to remove."
            )
            return

        directory_path = self.directories_table.item(selected_row, 1).text()

        reply = QMessageBox.question(
            self,
            "Confirm Removal",
            f"Are you sure you want to remove this directory from the index?\n\n{directory_path}",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        )

        if reply == QMessageBox.StandardButton.No:
            return

        try:
            dir_info = self.context.remove_directory(directory_path)

            # Ask if user wants to delete the database file
            if dir_info:
                db_path = Path(dir_info["db_path"])
                if db_path.exists():
                    delete_db_reply = QMessageBox.question(
                        self,
                        "Delete Database",
                        f"Do you also want to delete the database file?\n\n{db_path}",
                        QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                    )

                    if delete_db_reply == QMessageBox.StandardButton.Yes:
                        db_path.unlink()

            QMessageBox.information(
                self,
                "Success",
                f"Successfully removed directory from index:\n{directory_path}",
            )
        except DirectoryNotFoundError as e:
            QMessageBox.critical(self, "Error", f"Directory not found:\n{e}")
        except Exception as e:
            QMessageBox.critical(self, "Error", f"An error occurred:\n{e}")

    def open_app_directory(self):
        """Open the app directory in the system file manager."""
        try:
            app_data_dir = get_app_data_dir()

            # Open directory based on platform
            if platform.system() == "Windows":
                subprocess.run(["explorer", str(app_data_dir)])
            elif platform.system() == "Darwin":  # macOS
                subprocess.run(["open", str(app_data_dir)])
            else:  # Linux and other Unix-like systems
                subprocess.run(["xdg-open", str(app_data_dir)])

        except Exception as e:
            QMessageBox.warning(
                self, "Error", f"Failed to open database directory: {str(e)}"
            )
