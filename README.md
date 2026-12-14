# 🌸 Flower Classification with Transfer Learning (MobileNetV2 vs. Custom CNN)

A TensorFlow/Keras computer vision project that benchmarks a custom Convolutional Neural Network against **MobileNetV2 Transfer Learning** on the Kaggle Flowers Recognition dataset (4,317 images across 5 flower classes), complete with confusion-matrix analysis, **Grad-CAM** explainability, data augmentation + fine-tuning, and an interactive **Gradio** web interface.

---

## Results Summary

Both baseline models were trained for **10 epochs** using the Adam optimizer (`sparse_categorical_crossentropy`) on the exact same 80/20 split (`180×180` RGB images, normalized to `[0, 1]`, batch size `32`):

| Model | Architecture Highlights | Best Validation Accuracy |
|---|---|---:|
| **Custom CNN (`model_custom`)** | 3× (`Conv2D` 32/64/128 + `MaxPooling2D`) → `Flatten` → `Dense(128)` → `Dropout(0.5)` → `Softmax(5)` | **69.52%** |
| **Transfer Learning (`model_tl`)** | Frozen ImageNet `MobileNetV2` backbone → `GlobalAveragePooling2D` → `Dense(128)` → `Dropout(0.2)` → `Softmax(5)` | **87.60%** |
| **Fine-Tuned `MobileNetV2` (`model_ft`)** | Data augmentation + top 30 `MobileNetV2` layers unfrozen (`Adam 1e-5`, `EarlyStopping`), saved as `flower_mobilenetv2.keras` | Ready to run in notebook |

- **Improvement from Transfer Learning (frozen backbone):** **+18.08 percentage points** over training a CNN from scratch on the same dataset.

---

## Dataset

- **Source:** [Kaggle Flowers Recognition](https://www.kaggle.com/datasets/alxmamaev/flowers-recognition) (`/kaggle/input/flowers-recognition/flowers`)
- **Size:** `4,317` images across `5` flower classes
  - **Training set:** `3,454` images (80%)
  - **Validation set:** `863` images (20%, `seed=123`)

---

## Features Inside the Notebook

1. **Baseline vs. Transfer Learning Benchmark:** Side-by-side validation accuracy curve comparing the custom 3-block CNN and frozen `MobileNetV2`.
2. **Error Analysis:** Full validation-set confusion matrix (`sklearn.metrics.confusion_matrix` + `seaborn.heatmap`) and sample prediction visualization (`predict_and_plot`).
3. **Explainability (Grad-CAM):** `get_gradcam_heatmap` and `show_gradcam_sample` using `tf.GradientTape` on the `MobileNetV2` `Conv_1` layer to overlay visual attribution heatmaps onto validation images.
4. **Data Augmentation & Fine-Tuning:** `RandomFlip("horizontal_and_vertical")`, `RandomRotation(0.2)`, `RandomZoom(0.1)` plus fine-tuning the top 30 layers of `MobileNetV2` and saving `flower_mobilenetv2.keras`.
5. **Interactive Gradio App (`Flower AI Identifier`):** Upload or drag-and-drop any flower photo to get the top-3 predicted classes with properly normalized `[0, 1]` preprocessing.

---

## Tech Stack

- **Deep Learning:** TensorFlow / Keras (`MobileNetV2` ImageNet weights)
- **Data & Metrics:** NumPy, Pandas, scikit-learn
- **Visualization & Explainability:** Matplotlib, Seaborn, OpenCV (`cv2`), Grad-CAM (`tf.GradientTape`), `ipywidgets`
- **Web Interface:** Gradio (`gr.Interface`)

---

## Repository Structure

```
Flower-Classification-Transfer-Learning/
├── flower_classification.ipynb   # End-to-end training, fine-tuning, Grad-CAM, and Gradio notebook
└── README.md                     # Project overview, benchmark results, and usage guide
```

---

## How to Run

### Option 1: Kaggle (Recommended — dataset path is pre-configured)
1. Upload or import [`flower_classification.ipynb`](flower_classification.ipynb) into Kaggle Notebooks.
2. Attach the **Flowers Recognition** dataset (`alxmamaev/flowers-recognition`, mounted at `/kaggle/input/flowers-recognition/flowers`).
3. Enable GPU accelerator (optional, speeds up training) and click **Run All**.
4. Scroll to the Gradio cell (`demo.launch()`) to test predictions directly in the embedded UI or public Gradio share link.

### Option 2: Google Colab / Local Jupyter
1. Download the [Flowers Recognition](https://www.kaggle.com/datasets/alxmamaev/flowers-recognition) dataset and update `data_dir` in Cell 2 to your local folder path.
2. Install dependencies:
   ```bash
   pip install tensorflow numpy pandas matplotlib seaborn scikit-learn opencv-python gradio ipywidgets
   ```
3. Open and run `flower_classification.ipynb` cell by cell.
