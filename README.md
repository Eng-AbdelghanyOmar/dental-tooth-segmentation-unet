# Dental Tooth Segmentation System (U-Net & Flask)

An end-to-end **Dental Panoramic Radiograph Tooth Segmentation** system built with **PyTorch**, **`segmentation_models_pytorch` (U-Net with ResNet-34 encoder)**, **OpenCV**, **Albumentations**, and **Flask** — featuring a **bilingual (`English / Arabic`)** responsive web interface with drag-and-drop upload and **Original / Mask / Overlay** visualization.

> **Author:** [Abdelghany Omar](https://www.linkedin.com/in/abdelghany-omar/) — IT & Data Center Manager | M.Sc. Researcher in AI & Information Security | [GitHub](https://github.com/Eng-AbdelghanyOmar)

---

## Disclaimer (Research & Educational Use Only)

This project is strictly for **educational, academic, and research purposes**. It is **not** a certified medical device and must **not** be used for clinical diagnosis, treatment planning, or medical decision-making without validation and supervision by qualified dental professionals.

---

## Verified Validation Results (`20 Epochs`)

| Metric | Value |
| :--- | :---: |
| **Mean Dice Score** | **0.8972** (`89.72%`) |
| **Mean IoU (Jaccard)** | **0.8137** (`81.37%`) |
| **Final Train Loss** (`Dice + BCE`) | **0.1875** |
| **Final Validation Loss** (`Dice + BCE`) | **0.2202** |

*Training progression (Validation Dice):* Epoch 1 `0.7996` → Epoch 5 `0.8751` → Epoch 10 `0.8890` → Epoch 15 `0.8941` → **Epoch 20 `0.8972` (Best Model)**.

---

## Dataset Provenance

- **Dataset:** `humansintheloop/teeth-segmentation-on-dental-x-ray-images` (Teeth Segmentation PNG + JSON polygons)
- **Total Samples:** `598` panoramic dental X-ray radiographs
- **Train / Validation Split:** `478` training (`80%`) / `120` validation (`20%`, `random_state=42`, `shuffle=True`)
- **Annotations:** Exterior tooth polygons converted into binary masks (`0` / `255`) using OpenCV (`cv2.fillPoly`).

> *Note: Dataset files are not redistributed in this repository. Download directly from Kaggle and follow the dataset license and citation requirements.*

---

## Model & Training Configuration

- **Architecture:** `smp.Unet(encoder_name="resnet34", encoder_weights="imagenet", in_channels=3, classes=1, activation=None)`
- **Input Size:** `256 × 256` with ImageNet normalization (`mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`)
- **Augmentations (Train):** `HorizontalFlip(p=0.5)`, `RandomBrightnessContrast(p=0.3)` (Albumentations)
- **Loss Function:** Combined `DiceLoss(mode="binary") + BCEWithLogitsLoss`
- **Optimizer & Scheduler:** `AdamW` + `ReduceLROnPlateau`
- **Batch Size / Epochs:** `8` / `20` epochs on GPU
- **Inference Threshold:** `sigmoid` → `> 0.5`, resized back to original radiograph shape with green overlay visualization.

---

## Repository Structure

```text
dental-tooth-segmentation-unet/
├── notebooks/
│   └── tooth_segmentation_unet_training.ipynb  # Full Kaggle training, evaluation & export notebook
├── config.py                  # Paths, IMAGE_SIZE=256, and CUDA/CPU device config
├── model.py                   # U-Net (ResNet-34) model loader
├── utils.py                   # Preprocessing, mask postprocessing & overlay helpers
├── predict.py                 # End-to-end inference pipeline
├── app.py                     # Bilingual (EN/AR) Flask web application
├── requirements.txt    # Python dependencies
├── LICENSE             # Project license
├── templates/
│   └── index.html             # Responsive medical-themed drag-and-drop UI
└── models/
    └── best_model.pth         # Trained weights (~93 MB; download separately if excluded)
                                # Download: https://github.com/Eng-AbdelghanyOmar/dental-tooth-segmentation-unet/releases/download/v1.0.0/best_model.pth
```

---

## Running Locally (Security Note)

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Set a strong secret key via environment variable (never hardcode secrets):
   ```bash
   export FLASK_SECRET_KEY="$(python -c 'import secrets; print(secrets.token_hex(24))')"
   ```
3. Place `best_model.pth` inside `models/` and run:
   - Download `best_model.pth` (93.4 MB): [GitHub Releases v1.0.0](https://github.com/Eng-AbdelghanyOmar/dental-tooth-segmentation-unet/releases/download/v1.0.0/best_model.pth)
   ```bash
   python app.py
   ```
4. Open `http://127.0.0.1:5000`.

---

## License

MIT License — for educational and research use (see disclaimer above).
