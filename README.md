# CropCare AI — Explainable Crop Disease Detection, Severity Estimation & Treatment Recommendation

A Streamlit application that identifies diseases in **Tomato, Potato, and Corn** leaves using a MobileNetV2 transfer-learning classifier, explains the prediction with **Grad-CAM**, estimates the affected leaf area, and recommends treatment steps per disease.

> This is the self-contained, presentation-ready copy (`[project DDSEATRST]`, ~15 MB). It includes the trained model, all code, one-click Windows setup/launch scripts, and a compact **`Demo data set/`** with real leaf images for live demos. The full 615 MB training dataset is not bundled; add it only if you want to retrain.

## Features

- **Disease classification** across 17 classes (healthy + diseased) at 224×224 input resolution.
- **Explainability (Grad-CAM)** highlighting the leaf regions that most influenced the prediction, with bounding boxes around high-attention areas.
- **Severity estimation** as an explainable proxy combining a HSV-based lesion/non-green leaf mask with Grad-CAM hot regions, displayed on a gauge as an estimated percentage of affected tissue.
- **Treatment recommendations** with disease-specific guidance and severity hints.
- **Confidence breakdown** for the top 3 predicted classes.
- **Light / dark theme** toggle and optional sample images from `test/test`.

## Project Structure

| File | Purpose |
| --- | --- |
| `app.py` | Main Streamlit app: model loading, Grad-CAM, severity mask, diagnosis UI, treatments. |
| `best_model_mobilenetv2.h5` | Pretrained MobileNetV2 classifier weights (17 classes). |
| `train.py` | Transfer-learning training script; saves the best weights via `ModelCheckpoint`. |
| `evaluate_model.py` | Validation-set evaluation: classification report, accuracy, confusion matrix (`confusion_matrix.png`). |
| `clean_dataset.py` | Removes dataset folders whose names do not start with `Tomato`, `Potato`, or `Corn`. |
| `index.html` | Standalone static UI prototype with **mock/random results** (not connected to the trained model). |
| `requirements.txt` | Python package dependencies for the project. |
| `[ Project LIB INS ].bat` | One-click automatic setup: installs Python 3.11 if missing, creates `.venv`, installs all libraries, verifies the project. |
| `DDSEATRS.bat` | One-click launcher that starts the Streamlit app (runs setup first if needed). |
| `shortcut.md` | Step-by-step guide for the two Windows shortcut scripts. |
| `.streamlit/config.toml` | Streamlit theme and telemetry settings. |
| `Demo data set/` | Compact demo dataset: `valid/` (3 images × 17 classes = 51) and `train/` (2 images × 17 classes = 34), for live presentation demos. |
| `test/test/` | 30 sample leaf images for the "Use sample test image" option. |

## Model

`train.py` builds a frozen ImageNet-pretrained `MobileNetV2` (`include_top=False`, `224×224×3`) followed by:

```
preprocess_input -> GlobalAveragePooling2D -> Dense(256, relu) -> Dropout(0.3) -> Dense(17, softmax)
```

Trained with Adam (`lr=0.001`), categorical crossentropy, up to 10 epochs, `ModelCheckpoint` on `val_accuracy`, and `EarlyStopping(patience=3)`.

`app.py` rebuilds this architecture and loads `best_model_mobilenetv2.h5` with `load_weights` to avoid Keras deserialization issues, falling back to `load_model` if needed. Class names are read from the `valid` directory (with a built-in fallback list matching the training folder order).

## Supported Classes

- **Corn (maize):** Cercospora leaf spot / Gray leaf spot, Common rust, Northern Leaf Blight, healthy
- **Potato:** Early blight, Late blight, healthy
- **Tomato:** Bacterial spot, Early blight, Late blight, Leaf Mold, Septoria leaf spot, Spider mites (Two-spotted spider mite), Target Spot, Tomato mosaic virus, Tomato Yellow Leaf Curl Virus, healthy

## How to Run (from installing requirements to launching the project)

### Quick Start — One-Click Windows Shortcuts (Recommended)

No commands needed:

1. Double-click **`[ Project LIB INS ].bat`** once — it automatically checks/installs 64-bit Python 3.11, creates `.venv`, downloads and installs all requirements, and verifies the setup. (If SmartScreen appears: **More info** → **Run anyway**.)
2. Double-click **`DDSEATRS.bat`** every time you want to run the project — it launches the app and opens `http://localhost:8501` in your browser (or the next free port).

See `shortcut.md` for detailed shortcut steps and troubleshooting. The manual steps below explain the same process if you prefer a terminal.

### Live Presentation Demo (using `Demo data set/`)

1. Run `DDSEATRS.bat` and open the app in your browser.
2. In the sidebar, select **Use sample test image** (30 ready-to-use images from `test/test/`), or click **Choose a leaf image** and upload any image from `Demo data set/valid/<class>/` to show a specific disease with its predicted class name as the ground truth.
3. Show the **Diagnosis**, **Severity Estimate** gauge, **Treatment** card, **Grad-CAM + Markings**, **Affected Area Mask**, and **Confidence Breakdown** for each demo image.
4. `Demo data set/valid/` contains 3 real images for each of the 17 classes (51 total); `Demo data set/train/` contains 2 per class (34 total). The app uses the built-in class list matching these folder names, so the full 615 MB training dataset is not needed for inference or the presentation.

To retrain or run `evaluate_model.py`, place the full dataset at `New Plant Diseases Dataset(Augmented)/New Plant Diseases Dataset(Augmented)/{train,valid}` (or adjust the `DATA_DIR`/`VAL_DIR` paths in those scripts to point at `Demo data set`).

### 1. Prerequisites (Windows 10 / 11, 64-bit)

- **Python 3.11 (64-bit)** with `pip` ([download Python](https://www.python.org/downloads/release/python-3119/)). During installation, check **"Add Python to PATH"** and click **Install Now**. Python 3.11 is recommended because all pinned packages below are tested on it.
- **Internet connection** once, to download the Python packages. The pretrained `best_model_mobilenetv2.h5` and `Demo data set/` are already included, so no separate model/dataset download is needed.
- **~2 GB free disk space** for Python, TensorFlow, and the libraries.
- **No GPU required**: on native Windows, TensorFlow >= 2.11 runs on CPU; the GPU warning shown at startup is harmless.
- Open a terminal in the project folder: open the folder in File Explorer, click the address bar, type `cmd`, and press Enter (or use the terminal in VS Code / your IDE).
- Verify Python and pip:

```cmd
python --version
pip --version
```

If `python` is not recognized, use the `py` launcher (`py -3.11 --version`) in place of `python` in the commands below.

### 2. Required Python Libraries

All dependencies are pinned to tested versions in `requirements.txt`:

| Library | Import name | Used for | Tested version |
| --- | --- | --- | --- |
| `streamlit` | `streamlit` | Web app UI, file uploader, sidebar, caching | 1.68.0 |
| `tensorflow` | `tensorflow` / `keras` | MobileNetV2 model, training, inference, Grad-CAM gradients | 2.21.0 |
| `opencv-python` | `cv2` | Heatmap overlay, HSV lesion mask, bounding boxes | 5.1.0 |
| `pillow` | `PIL` | Image loading, RGB conversion, resizing | 12.3.0 |
| `numpy` | `numpy` | Array ops, predictions, mask calculations | 2.4.6 |
| `scikit-learn` | `sklearn` | Classification report & confusion matrix (`evaluate_model.py`) | 1.9.1 |
| `matplotlib` | `matplotlib` | Plotting the confusion matrix (`evaluate_model.py`) | 3.11.2 |
| `seaborn` | `seaborn` | Confusion matrix heatmap (`evaluate_model.py`) | 0.13.2 |

### 3. Download / Install the Requirements

In the terminal opened inside the project folder, create and activate an isolated virtual environment (recommended):

```cmd
python -m venv .venv
.venv\Scripts\activate
```

If PowerShell blocks the activation script, allow it for this terminal only:

```cmd
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.venv\Scripts\activate
```

Upgrade pip and install all libraries from `requirements.txt`:

```cmd
python -m pip install --upgrade pip
pip install -r requirements.txt
```

This downloads ~600 MB and can take several minutes. Alternatively, install the packages individually:

```cmd
pip install streamlit==1.68.0 tensorflow==2.21.0 opencv-python==5.1.0.95 pillow==12.3.0 numpy==2.4.6 scikit-learn==1.9.1 matplotlib==3.11.2 seaborn==0.13.2
```

Confirm the installation succeeded:

```cmd
python -c "import streamlit, tensorflow, cv2, PIL, numpy, sklearn, matplotlib, seaborn; print('All requirements installed')"
```

If a package fails to install, check that you are using **64-bit Python 3.11** and that `python -m pip` belongs to the same Python as `python` (`python -m pip --version`).

### 4. Run the Project

From the project root (with the virtual environment activated), start the Streamlit app:

```cmd
streamlit run app.py
```

Or, if using the `py` launcher: `py -3.11 -m streamlit run app.py`.

Streamlit opens the browser automatically (default **`http://localhost:8501`**). If it does not, open that URL manually. Use another port with `streamlit run app.py --server.port 8502`; stop the app with `Ctrl+C` in the terminal.

On first load, TensorFlow logs a CPU/GPU warning and takes a few seconds to load the model — this is normal. Once loaded, upload a JPG/PNG leaf image (or pick a sample in the sidebar under **Use sample test image**) to see the diagnosis, Grad-CAM overlay, affected-area mask, severity gauge, confidence breakdown, and treatment advice.

### 5. Optional Scripts

Run these from the project root only if you want to modify the dataset or model (the included `best_model_mobilenetv2.h5` is ready to use):

```cmd
python clean_dataset.py     # remove dataset folders not starting with Tomato/Potato/Corn
python train.py             # retrain MobileNetV2; overwrites best_model_mobilenetv2.h5
python evaluate_model.py    # validation accuracy, classification report, confusion_matrix.png
```

`index.html` can be opened directly in a browser as a visual prototype; its diagnosis, confidence, and severity values are simulated (not from the trained model).

## Notes

- Severity is a heuristic estimate of discolored/non-green leaf pixels plus high-attention Grad-CAM regions, not a calibrated agronomic measurement.
- The model was trained only on Tomato, Potato, and Corn leaves; other crops (e.g., the Apple images in `test/test/`) are outside its training scope.
- `clean_dataset.py` permanently deletes non-target class folders from the local dataset.
