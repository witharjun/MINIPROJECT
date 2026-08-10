# Deploying Your Headline Generator Website (Free)

This folder is a ready-to-deploy Streamlit web app. It already includes a working
`model_artifacts/` folder trained on the demo dataset, so you can deploy and test
it immediately — then swap in artifacts from your real-dataset training later.

## What's in this folder
- `app.py` — the website code
- `requirements.txt` — Python packages needed to run it
- `model_artifacts/` — your trained model + tokenizers (already included, working)
- `DEPLOYMENT_GUIDE.md` — this file

## Option A: Deploy online (Streamlit Community Cloud) — free, ~5 minutes

1. **Create a GitHub account** if you don't have one: github.com
2. **Create a new repository** (e.g. `news-headline-generator`), set it to Public
3. **Upload this entire `webapp` folder's contents** to that repo:
   - On GitHub, click "Add file" → "Upload files" → drag in `app.py`, `requirements.txt`, and the whole `model_artifacts` folder
   - Commit the changes
4. **Go to** [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub
5. Click **"New app"** → select your repository → set:
   - Branch: `main`
   - Main file path: `app.py`
6. Click **Deploy**. Wait 2-5 minutes for it to build.
7. You'll get a public URL like `https://your-app-name.streamlit.app` — this is your live website. Share this link in your project submission/demo.

## Option B: Run it locally first (to test before deploying)
```bash
cd webapp
pip install -r requirements.txt
streamlit run app.py
```
It will open in your browser at `http://localhost:8501`.

## Updating the app with your real-dataset model
After you retrain the notebook on a real dataset (see the main README) and run
the "Save the Model for the Web App" cell:
1. It creates a fresh `model_artifacts/` folder in your notebook's environment
2. Download that folder, and **replace** the `model_artifacts/` folder in this `webapp` directory with it
3. If deploying via GitHub: delete the old files in `model_artifacts/` on GitHub and upload the new ones (or just push the updated folder via git)
4. Streamlit Cloud auto-redeploys whenever you push changes to GitHub

## Notes for your submission
- Mention in your report that the demo uses TensorFlow/Keras models saved in `.keras` format, loaded once and cached (`@st.cache_resource`) so the site responds quickly after the first request.
- If your college wants a "multi-page" feel, you can extend `app.py` with more `st.tabs()` sections (e.g., "Demo", "About the Model", "Architecture Diagram") — ask me if you want this expanded.
