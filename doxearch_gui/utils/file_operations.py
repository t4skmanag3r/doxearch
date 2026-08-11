import os
import subprocess
import sys
from pathlib import Path

from PyQt6.QtWidgets import QMessageBox, QWidget


def open_path(parent: QWidget, path: str) -> None:
    """Open a file or folder with the OS default application."""
    target = Path(path)

    if not target.exists():
        QMessageBox.warning(
            parent,
            "Not Found",
            f"The file or folder does not exist:\n{path}",
        )
        return

    try:
        if sys.platform == "win32":
            os.startfile(path)
        elif sys.platform == "darwin":  # macOS
            subprocess.run(["open", path])
        else:  # Linux and other Unix-like
            subprocess.run(["xdg-open", path])
    except Exception as e:
        QMessageBox.critical(parent, "Error Opening", f"Could not open:\n{e}")
