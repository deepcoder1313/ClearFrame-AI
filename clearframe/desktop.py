from __future__ import annotations

import sys
import time
from pathlib import Path

from PySide6.QtCore import QThread, Signal
from PySide6.QtWidgets import (
    QApplication, QFileDialog, QHBoxLayout, QLabel, QLineEdit, QMainWindow,
    QMessageBox, QPushButton, QProgressBar, QTextEdit, QVBoxLayout, QWidget,
)
from clearframe.remove_background import process_video


def format_duration(seconds: float) -> str:
    seconds = max(0, int(seconds))
    hours, remainder = divmod(seconds, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours:
        return f"{hours:d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def default_output_path(source: Path) -> Path:
    # Preserve the original project's base name and add a suffix to avoid
    # overwriting the source video.
    return source.with_name(f"{source.stem}_transparent.mov")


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
        self.resize(720, 490)
        self.worker = None
        self.output_is_custom = False
        self.processing_started_at = None
        self.frame_started_at = None
        self.frame_start_count = 0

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
        self.log.setPlaceholderText("Processing stages, frame progress, elapsed time and errors appear here.")
        layout.addWidget(self.log, 1)
        self.setCentralWidget(root)

    def choose_source(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Choose video", "",
            "Videos (*.mp4 *.mov *.m4v *.avi *.mkv);;All files (*)"
        )
        if path:
            self.source.setText(path)
            if not self.output_is_custom:
                destination = default_output_path(Path(path))
                self.output.setText(str(destination))

    def choose_output(self):
        path, _ = QFileDialog.getSaveFileName(
            self, "Save transparent video",
            self.output.text() or "transparent.mov",
            "MOV video (*.mov)"
        )
        if path:
            if not path.lower().endswith(".mov"):
                path += ".mov"
            self.output.setText(path)
            self.output_is_custom = True

    def start_processing(self):
        source = self.source.text().strip()
        destination = self.output.text().strip()
        if not source or not Path(source).is_file():
            QMessageBox.warning(self, "Choose a video", "Please select an existing video.")
            return

        source_path = Path(source)
        if not destination or Path(destination) == source_path:
            destination = str(default_output_path(source_path))
            self.output.setText(destination)
            self.output_is_custom = False

        self.processing_started_at = time.monotonic()
        self.frame_started_at = None
        self.frame_start_count = 0

        self.run_button.setEnabled(False)
        self.progress.setRange(0, 0)
        self.progress.setFormat("Starting…")
        self.status.setText("Starting local AI processing…")
        self.log.append(f"Input: {source}")
        self.log.append(f"Output: {destination}")
        self.log.append("The output keeps the original project name and adds _transparent.")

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

        if "Encoding" in message:
            self.progress.setRange(0, 0)
            self.progress.setFormat("Encoding transparent MOV…")
        elif "Loading" in message or "Checking" in message:
            self.progress.setRange(0, 0)
            self.progress.setFormat("Working…")
        elif "Processing video frames" in message:
            # The next progress signal changes this to a determinate frame count.
            if self.progress.maximum() == 0:
                self.progress.setRange(0, 100)
                self.progress.setValue(0)
                self.progress.setFormat("Preparing frames…")

    def on_progress(self, current: int, total: int):
        now = time.monotonic()
        if current == 0:
            self.frame_started_at = None
            self.frame_start_count = 0
        elif self.frame_started_at is None:
            # Start ETA measurement after the first frame to reduce warm-up bias.
            self.frame_started_at = now
            self.frame_start_count = current

        elapsed = 0.0
        if self.processing_started_at is not None:
            elapsed = now - self.processing_started_at

        self.progress.setRange(0, total)
        self.progress.setValue(current)

        eta_text = "estimating time…"
        if self.frame_started_at is not None and current > self.frame_start_count and current < total:
            measured_frames = current - self.frame_start_count
            measured_seconds = max(0.001, now - self.frame_started_at)
            frames_per_second = measured_frames / measured_seconds
            remaining_seconds = (total - current) / max(frames_per_second, 0.001)
            eta_text = f"about {format_duration(remaining_seconds)} left"
        elif current >= total:
            eta_text = "frames complete"

        self.progress.setFormat(
            f"{current} / {total} frames | elapsed {format_duration(elapsed)} | {eta_text}"
        )
        self.status.setText(f"Processing video frames — {current} of {total}")

    def on_success(self, path: str):
        elapsed = 0.0
        if self.processing_started_at is not None:
            elapsed = time.monotonic() - self.processing_started_at
        duration_text = format_duration(elapsed)

        self.progress.setRange(0, 1)
        self.progress.setValue(1)
        self.progress.setFormat(f"Complete | total time {duration_text}")
        self.run_button.setEnabled(True)
        self.status.setText(f"Finished in {duration_text}")
        self.log.append(f"Saved: {path}")
        self.log.append(f"Total processing time: {duration_text}")
        QMessageBox.information(
            self, "Finished",
            f"Transparent video saved to:\\n{path}\\n\\nTotal time: {duration_text}"
        )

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
