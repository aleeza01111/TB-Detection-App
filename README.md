# PneumoScan AI — Tuberculosis (TB) Chest X-Ray Screening App

> **Disclaimer:** **Screening aid only, not a medical diagnosis.** Always consult a qualified radiologist or physician and confirm findings with standard clinical and microbiological testing (such as sputum AFB microscopy or GeneXpert MTB/RIF).

An end-to-end full-stack & machine learning web application for pulmonary tuberculosis screening from chest X-rays. Users upload a chest radiograph and receive:
- **Binary Classification (`Normal` / `TB`)** & confidence score from a PyTorch-trained **MobileNetV2** exported to **ONNX Runtime** (`8.46 MB`, zero PyTorch needed at inference time)
- **Grad-CAM / Backward-Free CAM Heatmap Overlay** computed directly from ONNX conv feature maps + final linear weights
- **Plain-Language AI Explanation & Next-Step Advice** generated via `NVIDIA_MODEL` (`nvidia/nemotron-3.5-lightning:free`) using `NVIDIA_API_KEY` (OpenRouter or NVIDIA NIM) with automatic clinical fallback guidance
- **Interactive 3D Lung Visualization** built with **Three.js / React Three Fiber** that rotates/zooms and reacts to the screening prediction (green for Normal, red tint for TB detected)

---

## Repository Structure

```text
tb-detection-app/
├── backend/                # FastAPI service (/health, /predict, /explain, /metrics) on ONNX Runtime
│   ├── api/index.py        # Vercel Python serverless entrypoint
│   ├── tests/              # Automated pytest suite for /health, /predict, /explain
│   ├── tb_model.onnx       # Self-contained exported ONNX model (8.46 MB)
│   ├── model_meta.json     # CAM linear weights & preprocessing metadata
│   ├── vercel.json         # Vercel serverless rewrites
│   ├── Dockerfile          # Lightweight ONNX container for Render / HF Spaces
│   └── requirements.txt    # onnxruntime + numpy + pillow + fastapi (no torch)
├── frontend/               # React (Vite) + Tailwind CSS + Three.js / React Three Fiber UI
│   ├── src/components/     # Interactive 3D lung anatomy component (Lungs3D.jsx)
│   ├── vercel.json         # Vercel SPA rewrite configuration
│   └── package.json
├── model/                  # Dataset downloader, CPU training script, ONNX exporter, metrics, plots
│   ├── samples/            # Held-out test sample X-rays for verification
│   ├── download_dataset.py
│   ├── train.py
│   ├── export_onnx.py      # Exports tb_model.pth -> ONNX + verifies CAM equivalence
│   ├── tb_model.pth        # Trained PyTorch weights (8.71 MB)
│   ├── tb_model.onnx       # Exported ONNX weights (8.46 MB)
│   ├── metrics.json        # Honest test-set evaluation metrics
│   └── evaluation_plots.png
├── docs/                   # Screenshots and deployment documentation
│   ├── DEPLOYMENT.md
│   ├── screenshot_tb.png
│   └── screenshot_normal.png
├── .env.example            # Environment variable template (placeholders only)
├── render.yaml             # Render Docker Blueprint
├── requirements.txt        # Combined Python dependencies (runtime + training + tests)
├── run.ps1                 # One-command launcher for Windows
└── run.sh                  # One-command launcher for macOS / Linux
```

---

## Dataset & Model Training

### Public Dataset Source
- **Dataset:** Montgomery County Chest X-Ray Set (U.S. National Library of Medicine / NIH)
  - 138 frontal chest X-rays (`80 Normal`, `58 TB`)
  - Downloaded programmatically via [`model/download_dataset.py`](model/download_dataset.py) from the public Kaggle NLM mirror (`raddar/tuberculosis-chest-xrays-montgomery`, with GitHub fallback `EgoEquusFebrianto/notmine_MontgomerySet`). Optional `--include-shenzhen` flag also supports the Shenzhen Hospital CXR Set.
  - **Citation:** Jaeger S, Candemir S, Antani S, Wang YX, Lu PX, Thoma G. *Two public chest X-ray datasets for computer-aided screening of pulmonary diseases.* Quant Imaging Med Surg. 2014;4(6):475-477.

### Training Approach (CPU-Friendly)
- **Architecture:** ImageNet-pretrained `MobileNetV2` (`192×192` input, binary logit head)
- **Split:** Stratified `70%` train (`96`) / `15%` val (`21`) / `15%` held-out test (`21`), `seed=42`
- **Class Imbalance:** Handled via `BCEWithLogitsLoss(pos_weight=1.400)`
- **Augmentations:** Random horizontal flip, ±8° rotation, small translation/scale affine jitter, brightness/contrast jitter
- **Schedule:** 3 head-only epochs (`lr=1e-3`) + 20 fine-tuning epochs on `features[11:]` (`lr=2.5e-4`, cosine annealing); decision threshold (`0.440`) calibrated strictly on the validation set

### Held-Out Test Metrics (`n = 21`)

| Metric | Value |
| --- | --- |
| **Accuracy** | `0.9524` (95.24%) |
| **Precision** | `0.9000` (90.00%) |
| **Recall (Sensitivity)** | `1.0000` (100.00%) |
| **F1 Score** | `0.9474` (94.74%) |
| **ROC-AUC** | `0.9537` |
| **Confusion Matrix** (`[Normal, TB]`) | `[[11, 1], [0, 9]]` |

![Model Evaluation Plots](model/evaluation_plots.png)

> *Note:* Because the Montgomery County test split has 21 held-out radiographs, metrics are reported directly on that exact split without inflation.

---

## Screenshots

### TB Screening Result + Side-by-Side Grad-CAM + Red 3D Lungs
![TB Screening UI](docs/screenshot_tb.png)

### Normal Screening Result + Grad-CAM Overlay + Green 3D Lungs
![Normal Screening UI](docs/screenshot_normal.png)

---

## Local Setup & Run Instructions

### Prerequisites
- Python `3.12+`
- Node.js `18+` (with `npm`)

### 1. Configure Environment Variables
Copy `.env.example` to `.env` in the repository root and fill in your credentials:
```bash
cp .env.example .env
```
Required variables in `.env`:
- `OPENROUTER_API_KEY` — OpenRouter API key
- `NVIDIA_MODEL` — e.g. `nvidia/nemotron-3.5-lightning:free`

### 2. Install Dependencies
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate

pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

cd frontend
npm install
cd ..
```

### 3. One-Command Run
- **Windows (PowerShell):**
  ```powershell
  .\run.ps1
  ```
- **macOS / Linux:**
  ```bash
  chmod +x run.sh && ./run.sh
  ```
Then open **http://localhost:5173** in your browser.

### 4. Manual Commands (Optional)
- **Download dataset & retrain model:**
  ```bash
  python model/download_dataset.py
  python model/train.py
  ```
- **Run FastAPI backend:**
  ```bash
  uvicorn --app-dir backend main:app --host 0.0.0.0 --port 8000
  ```
- **Run React frontend:**
  ```bash
  cd frontend && npm run dev
  ```
- **Run backend API tests:**
  ```bash
  pytest backend/tests/test_predict.py -v
  ```

---

## 3D Lung Model Credit
The interactive 3D lung anatomy in [`frontend/src/components/Lungs3D.jsx`](frontend/src/components/Lungs3D.jsx) uses custom procedural geometry created directly with **Three.js** and **React Three Fiber** (trachea rings, primary bronchi, 3 right lobes, 2 left lobes with cardiac notch, gentle breathing animation, and OrbitControls).

---

## Deployment
See [`docs/DEPLOYMENT.md`](docs/DEPLOYMENT.md) for exact Vercel project settings and environment variables:
- **Backend** on **Vercel Python Serverless** (`Root Directory: backend`, `backend/vercel.json`, `backend/api/index.py`, `NVIDIA_API_KEY`, `NVIDIA_MODEL` — ONNX Runtime bundle well under 500 MB)
- **Frontend** on **Vercel** (`Root Directory: frontend`, `frontend/vercel.json`, `VITE_API_URL`)
- **Alternative Container Backend**: Render (`render.yaml`, `backend/Dockerfile`) or Hugging Face Spaces (`backend/Dockerfile`)
