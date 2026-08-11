from PyQt6.QtCore import QThread, pyqtSignal

from doxearch.doxearch import Doxearch


class IndexWorker(QThread):
    """Worker thread for indexing operations."""

    progress = pyqtSignal(int, int, str)  # processed, total, status message
    finished = pyqtSignal(int)  # document count
    error = pyqtSignal(str)  # error message

    def __init__(self, doxearch: Doxearch):
        super().__init__()
        self.doxearch = doxearch

    def run(self):
        try:

            def progress_callback(processed: int, total: int, message: str):
                self.progress.emit(processed, total, message)

            self.progress.emit(0, 0, "Indexing documents...")
            self.doxearch.index_folder(progress_callback=progress_callback)
            doc_count = self.doxearch.index.get_document_count()
            self.finished.emit(doc_count)
        except Exception as e:
            self.error.emit(str(e))
