from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
import torch
from tqdm import tqdm
import imageio_ffmpeg


def bundled_path(relative: str) -> Path:
    """Resolve a resource from source checkout or PyInstaller's app bundle."""
    root = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent.parent))
    return root / relative


def load_model(device: torch.device):
    print("Loading bundled Robust Video Matting (MobileNetV3)...")
    rvm_repo = bundled_path("third_party/rvm")
    checkpoint = bundled_path("third_party/weights/rvm_mobilenetv3.pth")
    if not (rvm_repo / "hubconf.py").is_file():
        raise FileNotFoundError(f"Bundled RVM source was not found: {rvm_repo}")
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Bundled RVM checkpoint was not found: {checkpoint}")

    # The build workflow bundles the official RVM source and checkpoint.
    # This avoids a runtime Git/model download on the user's Mac.
    model = torch.hub.load(
        str(rvm_repo),
        "mobilenetv3",
        pretrained=False,
        source="local",
    )
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    return model.eval().to(device)


def encode_transparent_video(frames_dir: Path, source: Path, output: Path,
                             fps: float, ffmpeg: str, frame_count: int):
    pattern = str(frames_dir / "%08d.png")
    cmd = [
        ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
        "-framerate", f"{fps:.10f}", "-start_number", "0", "-i", pattern,
        "-i", str(source),
        "-map", "0:v:0", "-map", "1:a?",
        "-frames:v", str(frame_count),
        "-c:v", "prores_ks", "-profile:v", "4",
        "-pix_fmt", "yuva444p10le",
        "-c:a", "aac", "-b:a", "192k",
        "-movflags", "+faststart",
        str(output),
    ]
    print("Encoding transparent ProRes 4444 MOV...")
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(
            "FFmpeg could not create the transparent MOV.\n"
            f"Command: {' '.join(cmd)}\n"
            f"FFmpeg error: {result.stderr[-4000:]}"
        )


def process_video(input_path: Path, output_path: Path, device_name: str = "auto"):
    if not input_path.is_file():
        raise FileNotFoundError(f"Input video not found: {input_path}")

    if device_name == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_name)
        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested, but PyTorch cannot access an NVIDIA GPU.")

    torch.set_grad_enabled(False)
    if device.type == "cpu":
        torch.set_num_threads(max(1, min(8, torch.get_num_threads())))

    cap = cv2.VideoCapture(str(input_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {input_path}")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()

    if width <= 0 or height <= 0 or fps <= 0 or frame_count <= 0:
        raise RuntimeError("Could not read valid video dimensions, frame rate, or frame count.")

    print(f"Input: {width}x{height} | {fps:.3f} FPS | {frame_count} frames")
    print(f"Device: {device}")
    print("Output dimensions and frame rate are kept from the source video.")

    model = load_model(device)
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Full input resolution for the first quality-focused test build.
    downsample_ratio = 1.0

    with tempfile.TemporaryDirectory(prefix="clearframe_") as temp_name:
        frames_dir = Path(temp_name)
        cap = cv2.VideoCapture(str(input_path))
        rec = [None, None, None, None]
        written = 0

        with torch.inference_mode():
            for _ in tqdm(range(frame_count), desc="Removing background", unit="frame"):
                ok, bgr = cap.read()
                if not ok:
                    break
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                src = torch.from_numpy(rgb).to(device=device, dtype=torch.float32)
                src = src.permute(2, 0, 1).unsqueeze(0).div_(255.0)

                fgr, pha, *rec = model(src, *rec, downsample_ratio=downsample_ratio)
                foreground = fgr[0].clamp(0, 1).permute(1, 2, 0).cpu().numpy()
                alpha = pha[0, 0].clamp(0, 1).cpu().numpy()[..., None]
                rgba8 = np.round(np.concatenate((foreground, alpha), axis=2) * 255.0).astype(np.uint8)

                frame_path = frames_dir / f"{written:08d}.png"
                if not cv2.imwrite(str(frame_path), cv2.cvtColor(rgba8, cv2.COLOR_RGBA2BGRA)):
                    raise RuntimeError(f"Could not write temporary frame {frame_path}")
                written += 1

        cap.release()
        if written == 0:
            raise RuntimeError("No frames were processed.")

        encode_transparent_video(frames_dir, input_path, output_path, fps, ffmpeg, written)

    print("\nDone!")
    print(f"Output: {output_path.resolve()}")
    print(f"Output dimensions: {width}x{height}")
    print("Format: MOV / ProRes 4444 with alpha transparency")


def main():
    parser = argparse.ArgumentParser(
        description="Remove a person's video background locally with Robust Video Matting."
    )
    parser.add_argument("input", type=Path, help="Input video file")
    parser.add_argument("-o", "--output", type=Path, default=None)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    args = parser.parse_args()

    output = args.output or (Path("output") / f"{args.input.stem}_transparent.mov")
    try:
        process_video(args.input, output, args.device)
    except Exception as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
