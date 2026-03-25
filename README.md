# Smart Manufacturing Professional Dashboard

A modern **Streamlit** app-style dashboard for smart manufacturing output prediction with:

- Professional UI + theme presets (including dark mode style)
- Output prediction (`Parts Per Hour`)
- Charts (bar, pie) + **radar intelligence view**
- What‑if **scenario simulator**
- Built‑in chatbot panel (Executive / Technical / Mentor styles)
- Dataset explorer + session export

---

## Live demo (deployment link)

After you deploy, your live link will look like:

- `https://<your-app-name>.streamlit.app`

Follow the deployment steps below to generate the real live link.

---

## Run locally

### 1) Create/activate a virtual environment (recommended)

**Windows (PowerShell):**

```bash
python -m venv .venv
.venv\Scripts\Activate.ps1
```

### 2) Install dependencies

```bash
pip install -r requirements.txt
```

### 3) Start the app

```bash
streamlit run app.py
```

Open the URL Streamlit prints (usually `http://localhost:8501` or `http://localhost:8502`).

---

## Deploy on GitHub + Streamlit Community Cloud (recommended)

### 1) Push to GitHub

Make sure these files are in your repo:

- `app.py`
- `requirements.txt`
- `pipeline.pkl`
- `manufacturing_dataset_1000_samples.csv`

Notes:

- `pipeline.pkl` is ~12 MB, which is fine for GitHub.  
- If you don’t need it, you can remove `pipeline.zip` from the repo.

### 2) Create the live link

1. Go to Streamlit Community Cloud: `https://share.streamlit.io`
2. Click **New app**
3. Pick your GitHub repo + branch
4. Set **Main file path** to: `app.py`
5. Click **Deploy**

Streamlit will build and give you a public URL like:

- `https://<your-app-name>.streamlit.app`

---

## Customization (dashboard controls)

Use the sidebar to customize:

- Theme preset + accent color override
- Chart style and top‑N feature count
- Radar chart feature count
- Live prediction toggle
- Chatbot style
- Data preview and export

---

## Troubleshooting

### scikit-learn version warning when loading `pipeline.pkl`

If you see an `InconsistentVersionWarning`, it means the model file was created with a different scikit‑learn version.

This repo pins:

- `scikit-learn==1.6.1`

If your local environment differs, reinstall from `requirements.txt`.

---

## License

Add a license if you plan to publish publicly (MIT is common).

