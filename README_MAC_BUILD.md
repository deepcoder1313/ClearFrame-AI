# Build ClearFrame AI for an M1 Mac

## Create the installer
1. Open the repository's **Actions** tab.
2. Select **Build ClearFrame AI for Apple Silicon**.
3. Click **Run workflow** and choose the `main` branch.
4. When the job succeeds, open the workflow run and download the `ClearFrameAI_M1_dmg` artifact.

## Install on the Mac
1. Open `ClearFrameAI_M1.dmg`.
2. Drag `ClearFrame AI.app` to Applications.
3. This initial test build is unsigned and not notarized, so macOS may warn or block it. For a personal test build, proceed only if you trust this source. Do not bypass security warnings for software you do not trust.
4. Launch the app, choose a video, and click **Remove Background**.

## Notes
- The app targets Apple Silicon (arm64), including M1.
- The pretrained RVM model code and weights are bundled in the DMG, so initial processing does not need a model download.
- Video processing runs locally. No video is uploaded to a server.
- RVM is designed for people, not general object removal.
- The app currently uses CPU inference and may be slow on long videos.
- Transparent ProRes 4444 may appear black in players that do not display alpha correctly.
- This workflow creates an unsigned test DMG. Signing and notarization are still required for smoother distribution to other users.
