# Deployment Guide (Vercel Frontend + Vercel Python Serverless Backend)

This project is structured as two separate Vercel projects (or Vercel Frontend + Docker Backend on Render / Hugging Face Spaces):

---

## 1. Backend Deployment on Vercel (Python Serverless — Hobby Plan)

The backend uses **ONNX Runtime + NumPy + Pillow** only (no PyTorch/Torchvision) with a self-contained `8.46 MB` ONNX model (`backend/tb_model.onnx`) and backward-free CAM (`backend/model_meta.json`), keeping the entire Python serverless bundle well under Vercel's **500 MB** Hobby plan limit.

### Exact Vercel Project Settings (Backend)
1. In Vercel, click **Add New → Project** and import `aleeza01111/tb-detection-app`.
2. **Project Name**: e.g. `tb-detection-api`
3. **Root Directory**: `backend`
4. **Framework Preset**: `FastAPI` (or `Other` — Vercel auto-detects `backend/vercel.json` + `backend/api/index.py`)
5. **Build Command**: *(leave blank / default)*
6. **Output Directory**: *(leave blank / default)*
7. **Install Command**: *(leave blank / default; installs `backend/requirements.txt`)*
8. **Environment Variables**:
   - `NVIDIA_API_KEY` = `<your OpenRouter or NVIDIA API key>` (if it starts with `nvapi-`, `integrate.api.nvidia.com/v1` is used automatically; otherwise `openrouter.ai/api/v1` is used)
   - `NVIDIA_MODEL` = `nvidia/nemotron-3.5-lightning:free` (or your chosen NVIDIA NIM / OpenRouter model ID)
9. Click **Deploy** and copy the deployed backend URL (e.g., `https://tb-detection-api.vercel.app`).
10. Verify `https://<your-backend>.vercel.app/health` returns `{"status":"ok","model_loaded":true,"runtime":"onnxruntime",...}`.

> **Note on Vercel Hobby Payload Limit:** Vercel serverless functions enforce a 4.5 MB request body limit. Standard chest X-ray PNG/JPG uploads under ~4 MB work directly; larger 4000×4000 scans should be resized before upload.

---

## 2. Frontend Deployment on Vercel

1. In Vercel, click **Add New → Project** and import `aleeza01111/tb-detection-app` again as a second project.
2. **Project Name**: e.g. `tb-detection-app`
3. **Root Directory**: `frontend`
4. **Framework Preset**: `Vite`
5. **Build Command**: `npm run build`
6. **Output Directory**: `dist`
7. **Environment Variables**:
   - `VITE_API_URL` = `https://<your-backend-vercel-url>` (with **no trailing slash**, e.g. `https://tb-detection-api.vercel.app`)
8. Click **Deploy**. CORS on the backend allows all origins (`*`).

---

## 3. Alternative Backend Hosting (Render / Hugging Face Spaces Docker)
If you prefer container hosting without Vercel's 4.5 MB request-body limit, `backend/Dockerfile` and `render.yaml` deploy the same lightweight ONNX Runtime FastAPI server:
- **Render**: New Blueprint (`render.yaml`) or Docker Web Service (`Dockerfile Path: ./backend/Dockerfile`, `Docker Context: .`), set `NVIDIA_API_KEY` and `NVIDIA_MODEL`.
- **Hugging Face Spaces**: Docker Space on port `7860` with `backend/` files and `NVIDIA_API_KEY` + `NVIDIA_MODEL` secrets.
