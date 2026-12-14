# 🌸 Flower Classification with Transfer Learning (MobileNetV2 vs. Custom CNN)

A TensorFlow/Keras computer vision project that benchmarks a custom Convolutional Neural Network against **MobileNetV2 Transfer Learning** on the Kaggle Flowers Recognition dataset (4,317 images across 5 flower classes), complete with confusion-matrix analysis, **Grad-CAM** explainability, data augmentation experiments, and an interactive **Gradio** web interface.

---

## Results Summary

Both models were trained for **10 epochs** using the Adam optimizer (`sparse_categorical_crossentropy`) on the exact same 80/20 split (`180×180` RGB images, normalized to `[0, 1]`, batch size `32`):

| Model | Architecture Highlights | Best Validation Accuracy |
|---|---|---:|
| **Custom CNN (`model_custom`)** | 3× (`Conv2D` 32/64/128 + `MaxPooling2D`) → `Flatten` → `Dense(128)` → `Dropout(0.5)` → `Softmax(5)` | **69.52%** |
| **Transfer Learning (`model_tl`)** | Frozen ImageNet `MobileNetV2` backbone → `GlobalAveragePooling2D` → `Dense(128)` → `Dropout(0.2)` → `Softmax(5)` | **87.60%** |

- **Total improvement from Transfer Learning:** **+18.08 percentage points** over training a CNN from scratch on the same dataset.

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
3. **Explainability (Grad-CAM):** `get_gradcam_heatmap` implementation using `tf.GradientTape` to inspect which regions of a flower image drive the predicted class.
4. **Data Augmentation Exploration:** Visualizes `RandomFlip("horizontal_and_vertical")`, `RandomRotation(0.2)`, and `RandomZoom(0.1)` plus interactive `ipywidgets` sliders.
5. **Interactive Gradio App (`🌸 Flower AI Identifier`):** Upload or drag-and-drop any flower photo to get the top-3 predicted classes with confidence scores.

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
├── notebook7fc2e55f88.ipynb   # End-to-end training, evaluation, Grad-CAM, and Gradio notebook
└── README.md                  # Project overview, benchmark results, and usage guide
```

---

## How to Run

### Option 1: Kaggle (Recommended — dataset path is pre-configured)
1. Upload or import [`notebook7fc2e55f88.ipynb`](notebook7fc2e55f88.ipynb) into Kaggle Notebooks.
2. Attach the **Flowers Recognition** dataset (`alxmamaev/flowers-recognition`, mounted at `/kaggle/input/flowers-recognition/flowers`).
3. Enable GPU accelerator (optional, speeds up training) and click **Run All**.
4. Scroll to the Gradio cell (`demo.launch()`) to test predictions directly in the embedded UI or public Gradio share link.

### Option 2: Google Colab / Local Jupyter
1. Download the [Flowers Recognition](https://www.kaggle.com/datasets/alxmamaev/flowers-recognition) dataset and update `data_dir` in Cell 2 to your local folder path.
2. Install dependencies:
   ```bash
   pip install tensorflow numpy pandas matplotlib seaborn scikit-learn opencv-python gradio ipywidgets
   ```
3. Open and run `notebook7fc2e55f88.ipynb` cell by cell.
