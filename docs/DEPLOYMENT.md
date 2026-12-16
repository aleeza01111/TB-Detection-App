# Deployment Guide (Vercel + Render / Hugging Face Spaces)

This project is structured for split deployment:
- **Frontend (`/frontend`)** → **Vercel** (static React + Vite build)
- **Backend (`/backend` + `/model/tb_model.pth`)** → **Render** or **Hugging Face Spaces** (Docker)

---

## 1. Backend Deployment

### Option A: Render (Docker Web Service)
1. Push the repository to GitHub (make sure `model/tb_model.pth` and `model/metrics.json` are committed, and `.env` is **never** committed).
2. In Render, click **New + → Web Service** (or **New + → Blueprint** using the root `render.yaml`).
3. Configure:
   - **Runtime**: `Docker`
   - **Dockerfile Path**: `./backend/Dockerfile`
   - **Docker Context**: `.` (repository root so `backend/` and `model/` are copied)
   - **Health Check Path**: `/health`
4. Set Environment Variables on Render:
   - `OPENROUTER_API_KEY` = your OpenRouter API key
   - `NVIDIA_MODEL` = `nvidia/nemotron-3.5-lightning:free`
   - `ALLOWED_ORIGINS` = `https://your-vercel-app.vercel.app` (or comma-separated origins)
5. Deploy and copy your Render service URL (e.g., `https://tb-detection-api.onrender.com`).

### Option B: Hugging Face Spaces (Docker Space)
1. Create a new Space on Hugging Face with **SDK: Docker** (blank template).
2. Copy or push `backend/`, `model/tb_model.pth`, `model/metrics.json`, and rename/place `backend/Dockerfile` as the root `Dockerfile` (note: HF Spaces expects `Dockerfile` at the Space root, listening on port `7860`, which `backend/Dockerfile` already defaults to via `PORT=7860`).
3. In Space **Settings → Variables and secrets**, add:
   - Secret `OPENROUTER_API_KEY` = your OpenRouter API key
   - Variable `NVIDIA_MODEL` = `nvidia/nemotron-3.5-lightning:free`
   - Variable `ALLOWED_ORIGINS` = `https://your-vercel-app.vercel.app`
4. Copy your Space direct URL (e.g., `https://your-user-tb-detection-api.hf.space`).

---

## 2. Frontend Deployment (Vercel)
1. In Vercel, click **Add New → Project** and import your GitHub repo.
2. Configure:
   - **Root Directory**: `frontend`
   - **Framework Preset**: `Vite`
   - **Build Command**: `npm run build`
   - **Output Directory**: `dist`
3. Set Environment Variables on Vercel:
   - `VITE_API_URL` = your deployed backend URL (e.g., `https://tb-detection-api.onrender.com`, with **no trailing slash**)
4. Deploy. Update `ALLOWED_ORIGINS` on your backend host to match your exact Vercel production URL if restricting CORS.
