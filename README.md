# ClearFrame AI

A local desktop MVP for removing a person's video background with Robust Video Matting (RVM).

**Current target:** Apple Silicon Mac (M1 and later).

## Current MVP
- Select a local video file from a desktop window.
- Run RVM MobileNetV3 locally.
- Export a ProRes 4444 MOV with an alpha channel.
- Preserve the input frame dimensions and frame rate.

## Important limitations
- RVM is intended for human subjects, not arbitrary object removal.
- The current application uses CPU inference and can be slow on long or high-resolution videos.
- The first processing run downloads the RVM model code and pretrained weights using Torch Hub. Internet is needed once; later runs can use the local Torch Hub cache.
- Some video players show transparent regions as black. Check transparency in an alpha-aware editor.
- The first macOS build is an unsigned test build. It is not notarized. For public distribution, sign it with an Apple Developer ID and notarize it.
- Check third-party licenses before redistributing the app or bundled dependencies.

## Build for Apple Silicon
See [README_MAC_BUILD.md](README_MAC_BUILD.md). The GitHub Actions workflow uses a native Apple Silicon hosted runner to package the app into a DMG.
