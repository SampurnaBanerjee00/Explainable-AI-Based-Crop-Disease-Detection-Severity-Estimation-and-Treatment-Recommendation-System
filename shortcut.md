# Shortcut Steps (Windows)

Two double-click files are included in this folder so you can run the project without typing commands.

| File | What it does | When to use |
| --- | --- | --- |
| `[ Project LIB INS ].bat` | One-time automatic setup, A to Z | First time, or after reinstalling Windows / moving the project |
| `DDSEATRS.bat` | Launches the Streamlit web app | Every time you want to use the app |

## Step 1 — Run the automatic installer once

1. Open the project folder in File Explorer.
2. Double-click **`[ Project LIB INS ].bat`**.
3. If Windows SmartScreen appears, click **More info** → **Run anyway**.
4. If User Account Control (UAC) asks for permission, click **Yes**.

It automatically performs all of these:

- Checks for **64-bit Python 3.11**; if missing, installs it silently using `winget` or the official python.org installer.
- Recreates `requirements.txt` and `.streamlit/config.toml` if they are missing.
- Creates a virtual environment `.venv` inside the project folder.
- Upgrades `pip` and installs every required library from `requirements.txt` (with a fallback to compatible versions if a pinned version is unavailable).
- Verifies all libraries import correctly and checks for `app.py` and `best_model_mobilenetv2.h5`.

Requires an internet connection and ~2 GB of free disk space. The first run takes several minutes; wait until you see **SETUP COMPLETE**.

## Step 2 — Run the project (every time)

1. Double-click **`DDSEATRS.bat`**.
2. If setup was not done yet, it automatically runs `[ Project LIB INS ].bat` first.
3. It picks a free port (8501, 8502, or 8503), starts Streamlit, and opens your browser at `http://localhost:8501` (or the chosen port).
4. Upload a JPG/PNG Tomato, Potato, or Corn leaf image (or choose a sample in the sidebar) to see the diagnosis, Grad-CAM heatmap, severity gauge, and treatment advice.

To stop the app, press **Ctrl+C** in the terminal window or close that window.

## Troubleshooting

- **"Python was not found" / installer cannot install Python:** install 64-bit Python 3.11 manually from https://www.python.org/downloads/release/python-3119/, tick **Add Python to PATH**, then run `[ Project LIB INS ].bat` again.
- **pip download errors:** check your internet connection, disable VPN/proxy temporarily, and run `[ Project LIB INS ].bat` again (pip resumes via cache).
- **Antivirus blocks the `.bat` file:** allow the file or add the project folder to your antivirus exclusion list.
- **TensorFlow GPU warning:** harmless — the app runs on CPU on native Windows.
- **"best_model_mobilenetv2.h5 is missing":** the model file should be in the project folder; if not, run `python train.py` to regenerate it from the included dataset.
