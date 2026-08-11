from PyQt6.QtWidgets import QMainWindow, QMessageBox, QTabWidget, QVBoxLayout, QWidget

from doxearch_gui.context import AppContext
from doxearch_gui.tabs.directories_tab import DirectoriesTab
from doxearch_gui.tabs.documents_tab import DocumentsTab
from doxearch_gui.tabs.index_tab import IndexTab
from doxearch_gui.tabs.models_tab import ModelsTab
from doxearch_gui.tabs.search_tab import SearchTab


class DoxearchGUI(QMainWindow):
    """Main GUI window for Doxearch."""

    def __init__(self):
        super().__init__()

        self.context = AppContext()
        self.context.active_directory_warning.connect(self._show_warning)
        self.context.active_directory_error.connect(self._show_error)

        self.setWindowTitle("Doxearch - Document Search Engine")
        self.setGeometry(100, 100, 1000, 700)

        self.init_ui()

        # Trigger the initial load now that all tabs are constructed and
        # already listening for context signals.
        self.context.reload_active_directory()

    def init_ui(self):
        """Initialize the user interface."""
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QVBoxLayout(central_widget)

        tabs = QTabWidget()
        main_layout.addWidget(tabs)

        tabs.addTab(SearchTab(self.context), "Search")
        tabs.addTab(IndexTab(self.context), "Index")
        tabs.addTab(DocumentsTab(self.context), "Documents")
        tabs.addTab(DirectoriesTab(self.context), "Directories")
        tabs.addTab(ModelsTab(self.context), "Models")

    def _show_warning(self, title: str, message: str):
        QMessageBox.warning(self, title, message)

    def _show_error(self, title: str, message: str):
        QMessageBox.critical(self, title, message)
