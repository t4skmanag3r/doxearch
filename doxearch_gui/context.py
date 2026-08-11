from pathlib import Path
from typing import Optional

from PyQt6.QtCore import QObject, pyqtSignal

from doxearch.context_manager import DirectoryContextManager
from doxearch.doc_index.sqlite_index.sqlite_index import SQLiteIndex
from doxearch.doxearch import Doxearch
from doxearch.exceptions import DirectoryNotFoundError
from doxearch.model_manager import ModelManager
from doxearch.tokenizer.spacy_tokenizer.spacy_tokenizer import SpacyTokenizer
from doxearch.utils.app_dir import get_app_data_dir


class AppContext(QObject):
    """Shared state and cross-tab notifications for the GUI.

    Owns the resources every tab needs (context DB, model manager, the
    currently active Doxearch instance) and emits signals for the events
    that used to be direct cross-method calls on the monolithic window:
    switching/reloading the active directory, the indexed-directories list
    changing, and the available-models list changing.
    """

    active_directory_changed = pyqtSignal()
    active_directory_warning = pyqtSignal(str, str)  # title, message
    active_directory_error = pyqtSignal(str, str)  # title, message
    directories_changed = pyqtSignal()
    models_changed = pyqtSignal()

    def __init__(self):
        super().__init__()

        self.app_data_dir = get_app_data_dir()
        self.context_db_path = self.app_data_dir / "context_manager.db"
        self.context_manager = DirectoryContextManager(
            db_path=str(self.context_db_path)
        )

        self.models_dir = self.app_data_dir / "models"
        self.model_manager = ModelManager(models_dir=self.models_dir)

        self.current_doxearch: Optional[Doxearch] = None

    def reload_active_directory(self):
        """Reload `current_doxearch` from the context DB's active directory."""
        active_dir = self.context_manager.get_active_directory()

        if not active_dir:
            self.current_doxearch = None
            self.active_directory_changed.emit()
            return

        directory_path = active_dir["directory_path"]
        folder = Path(directory_path)
        db_path = active_dir["db_path"]
        model = active_dir["tokenizer_model_name"]
        lemmatization_enabled = active_dir.get("lemmatization_enabled", True)
        stemming_enabled = active_dir.get("stemming_enabled", False)

        try:
            if not self.model_manager.is_model_available(model):
                self.active_directory_warning.emit(
                    "Model Not Available",
                    f"The model '{model}' required for the active directory is not available.\n\n"
                    f"Directory: {directory_path}\n\n"
                    f"Please download the model from the Models tab or set a different directory as active.",
                )
                self.current_doxearch = None
                self.active_directory_changed.emit()
                return

            index = SQLiteIndex(db_path=db_path)

            model_path = None
            if self.model_manager.is_model_in_downloads(model):
                model_path = str(self.model_manager.models_dir / model)

            tokenizer = SpacyTokenizer(
                model=model,
                use_lemmatization=lemmatization_enabled,
                use_stemming=stemming_enabled,
                disable=["parser", "ner"],
                model_path=model_path,
            )
            self.current_doxearch = Doxearch(folder, index, tokenizer)
        except Exception as e:
            self.active_directory_error.emit(
                "Error Loading Active Directory",
                f"Failed to load active directory:\n{directory_path}\n\nError: {str(e)}",
            )
            self.current_doxearch = None

        self.active_directory_changed.emit()

    def set_active_directory(self, directory_path: str):
        """Set the given directory as active, raising DirectoryNotFoundError on failure."""
        self.context_manager.set_active_directory(directory_path)
        self.reload_active_directory()
        self.directories_changed.emit()

    def remove_directory(self, directory_path: str) -> Optional[dict]:
        """Remove a directory from the index, closing its DB handle if active.

        Returns the removed directory's info (for the caller to optionally
        offer deleting its DB file), or None if it wasn't found. Raises
        DirectoryNotFoundError if the directory isn't registered.
        """
        dir_info = self.context_manager.get_directory_info(directory_path)

        # Close and release the SQLite index if it's the currently loaded
        # directory, otherwise its open file handle blocks deletion on Windows.
        if (
            self.current_doxearch
            and str(self.current_doxearch.folder_path) == directory_path
        ):
            self.current_doxearch.index.close()
            self.current_doxearch = None

        self.context_manager.remove_indexed_directory(directory_path)

        self.directories_changed.emit()
        self.reload_active_directory()

        return dir_info

    def notify_indexing_finished(self):
        """Refresh active-directory state and the directories list after indexing."""
        self.reload_active_directory()
        self.directories_changed.emit()

    def notify_models_changed(self):
        """Notify tabs that the available/downloaded models list changed."""
        self.models_changed.emit()
