import multiprocessing
import sys

from PyQt6.QtWidgets import QApplication

from doxearch_gui.app_window import DoxearchGUI


def main():
    """Main entry point for the GUI application."""
    app = QApplication(sys.argv)

    # Set application style
    app.setStyle("Fusion")

    window = DoxearchGUI()
    window.show()

    sys.exit(app.exec())


if __name__ == "__main__":
    # Required so that indexing worker processes (spawned for parallel
    # parsing/tokenization) behave correctly in a frozen/Nuitka-built exe.
    multiprocessing.freeze_support()
    main()
