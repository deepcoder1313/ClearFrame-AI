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
    status_changed = Signal(str)
    progress_changed = Signal(int, int)

    def __init__(self, source: str, destination: str):
        super().__init__()
        self.source = source
        self.destination = destination

    def report_progress(self, message: str, current: int, total: int):
        self.status_changed.emit(message)
        if total > 0:
            self.progress_changed.emit(current, total)

    def run(self):
        try:
            # Auto selects Apple Metal (MPS) on supported M1/M2/M3/M4 Macs,
            # otherwise it falls back to CPU.
            process_video(
                Path(self.source),
                Path(self.destination),
                "auto",
                progress_callback=self.report_progress,
            )
            self.succeeded.emit(self.destination)
        except Exception as exc:
            self.failed.emit(f"{type(exc).__name__}: {exc}")


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("ClearFrame AI")
        self.resize(700, 470)
        self.worker = None

        root = QWidget()
        layout = QVBoxLayout(root)
        heading = QLabel("ClearFrame AI")
        heading.setStyleSheet("font-size: 27px; font-weight: 700;")
        layout.addWidget(heading)
        layout.addWidget(QLabel(
            "Remove a person's background locally. On Apple Silicon, ClearFrame tries "
            "Apple Metal GPU acceleration and falls back to CPU when unavailable."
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
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        self.progress.setFormat("Ready")
        layout.addWidget(self.progress)

        self.run_button = QPushButton("Remove Background")
        self.run_button.clicked.connect(self.start_processing)
        layout.addWidget(self.run_button)

        self.log = QTextEdit()
        self.log.setReadOnly(True)
        self.log.setPlaceholderText("Processing stages, frame count and errors appear here.")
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
        self.progress.setRange(0, 0)
        self.progress.setFormat("Working…")
        self.status.setText("Starting local AI processing…")
        self.log.append(f"Input: {source}")
        self.log.append(f"Output: {destination}")

        self.worker = Worker(source, destination)
        self.worker.status_changed.connect(self.on_status)
        self.worker.progress_changed.connect(self.on_progress)
        self.worker.succeeded.connect(self.on_success)
        self.worker.failed.connect(self.on_failure)
        self.worker.start()

    def on_status(self, message: str):
        self.status.setText(message)
        if not self.log.document().blockCount() or self.log.toPlainText().splitlines()[-1:] != [message]:
            self.log.append(message)
        if "Encoding" in message or "Loading" in message or "Checking" in message:
            self.progress.setRange(0, 0)
            self.progress.setFormat("Working…")

    def on_progress(self, current: int, total: int):
        self.progress.setRange(0, total)
        self.progress.setValue(current)
        self.progress.setFormat(f"{current} / {total} frames")

    def on_success(self, path: str):
        self.progress.setRange(0, 1)
        self.progress.setValue(1)
        self.progress.setFormat("Complete")
        self.run_button.setEnabled(True)
        self.status.setText("Finished")
        self.log.append(f"Saved: {path}")
        QMessageBox.information(self, "Finished", f"Transparent video saved to:\n{path}")

    def on_failure(self, message: str):
        self.progress.setRange(0, 1)
        self.progress.setValue(0)
        self.progress.setFormat("Failed")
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
