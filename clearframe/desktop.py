from __future__ import annotations

import sys
from pathlib import Path

from PySide6.QtCore import QThread, Signal
from PySide6.QtWidgets import (
    QApplication, QFileDialog, QHBoxLayout, QLabel, QLineEdit, QMainWindow,
    QMessageBox, QPushButton, QProgressBar, QTextEdit, QVBoxLayout, QWidget,
)
from clearframe.remove_background import process_video


class Worker(QThread):
    succeeded = Signal(str)
    failed = Signal(str)

    def __init__(self, source: str, destination: str):
        super().__init__()
        self.source = source
        self.destination = destination

    def run(self):
        try:
            process_video(Path(self.source), Path(self.destination), "cpu")
            self.succeeded.emit(self.destination)
        except Exception as exc:
            self.failed.emit(str(exc))


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("ClearFrame AI")
        self.resize(680, 430)
        self.worker = None

        root = QWidget()
        layout = QVBoxLayout(root)
        heading = QLabel("ClearFrame AI")
        heading.setStyleSheet("font-size: 27px; font-weight: 700;")
        layout.addWidget(heading)
        layout.addWidget(QLabel(
            "Remove a person's background locally. The AI model is included with this app."
        ))

        source_row = QHBoxLayout()
        self.source = QLineEdit()
        self.source.setPlaceholderText("Choose an input video…")
        choose_source = QPushButton("Choose video")
        choose_source.clicked.connect(self.choose_source)
        source_row.addWidget(self.source, 1)
        source_row.addWidget(choose_source)
        layout.addLayout(source_row)

        output_row = QHBoxLayout()
        self.output = QLineEdit()
        self.output.setPlaceholderText("Output MOV path")
        choose_output = QPushButton("Save as…")
        choose_output.clicked.connect(self.choose_output)
        output_row.addWidget(self.output, 1)
        output_row.addWidget(choose_output)
        layout.addLayout(output_row)

        self.status = QLabel("Ready")
        layout.addWidget(self.status)
        self.progress = QProgressBar()
        self.progress.setRange(0, 0)
        self.progress.hide()
        layout.addWidget(self.progress)

        self.run_button = QPushButton("Remove Background")
        self.run_button.clicked.connect(self.start_processing)
        layout.addWidget(self.run_button)

        self.log = QTextEdit()
        self.log.setReadOnly(True)
        self.log.setPlaceholderText("Processing status appears here.")
        layout.addWidget(self.log, 1)
        self.setCentralWidget(root)

    def choose_source(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Choose video", "",
            "Videos (*.mp4 *.mov *.m4v *.avi *.mkv);;All files (*)"
        )
        if path:
            self.source.setText(path)
            if not self.output.text():
                source = Path(path)
                self.output.setText(str(source.with_name(source.stem + "_transparent.mov")))

    def choose_output(self):
        path, _ = QFileDialog.getSaveFileName(
            self, "Save transparent video", self.output.text() or "transparent.mov",
            "MOV video (*.mov)"
        )
        if path:
            if not path.lower().endswith(".mov"):
                path += ".mov"
            self.output.setText(path)

    def start_processing(self):
        source = self.source.text().strip()
        destination = self.output.text().strip()
        if not source or not Path(source).is_file():
            QMessageBox.warning(self, "Choose a video", "Please select an existing video.")
            return
        if not destination:
            path = Path(source)
            destination = str(path.with_name(path.stem + "_transparent.mov"))
            self.output.setText(destination)

        self.run_button.setEnabled(False)
        self.progress.show()
        self.status.setText("Processing locally. Longer videos may take time…")
        self.log.append("Starting AI background removal…")

        self.worker = Worker(source, destination)
        self.worker.succeeded.connect(self.on_success)
        self.worker.failed.connect(self.on_failure)
        self.worker.start()

    def on_success(self, path: str):
        self.progress.hide()
        self.run_button.setEnabled(True)
        self.status.setText("Finished")
        self.log.append(f"Saved: {path}")
        QMessageBox.information(self, "Finished", f"Transparent video saved to:\n{path}")

    def on_failure(self, message: str):
        self.progress.hide()
        self.run_button.setEnabled(True)
        self.status.setText("Processing failed")
        self.log.append(f"ERROR: {message}")
        QMessageBox.critical(self, "ClearFrame AI error", message)


def main():
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
