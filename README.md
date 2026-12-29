![NeuroRisk Banner](banner.png)
# NeuroRisk Clinical

Clinical decision support platform for Alzheimer's risk assessment  
*Educational & research use only.*

---

🚀 Live App: [neurorisk-clinical-pro.streamlit.app](https://neurorisk-clinical-pro.streamlit.app/)
# 🧠 NeuroRisk Clinical — Premium Clinical Decision Support

High-accuracy educational platform for early Alzheimer's risk assessment.

**Live Demo (after deploy):**  
`https://YOUR-APP-NAME.streamlit.app`

---

## ✨ Features

- Ultra-premium dark glassmorphism UI
- Real-time risk probability with interactive gauge
- Clinical interpretation engine
- 3 ready-to-use patient presets (Healthy / Mild / High Risk)
- Model performance dashboard (Accuracy, F1, AUC)
- Dataset explorer with interactive charts
- 20 clinical features (cognitive, imaging, biomarkers, genetics)

---

## 📊 Model Performance

| Model                 | Accuracy | F1     | AUC    |
|-----------------------|----------|--------|--------|
| Logistic Regression   | 96.8%    | 0.968  | 0.996  |
| Ensemble (Voting)     | 94.8%    | 0.949  | 0.991  |
| Gradient Boosting     | 91.4%    | 0.916  | 0.975  |
| Random Forest         | 87.8%    | 0.879  | 0.960  |

Primary production model: **Logistic Regression**.

---

## 🚀 Run Locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

---

## ☁️ Deploy on Streamlit Cloud (Public Link for LinkedIn)

1. Create a **new public** repository on GitHub (recommended name: `NeuroRisk-Ultra`)
2. Upload **all** files from this folder (including the `models/` directory)
3. Go to → [https://share.streamlit.io](https://share.streamlit.io)
4. Click **New app**
5. Select your repository → Branch: `main` → Main file path: `app.py`
6. Click **Deploy**

After 1–3 minutes you receive a permanent public link like:

```
https://neurorisk-clinical.streamlit.app
```

Put this link on LinkedIn. Anyone can open it and test the system without installing anything.

---

## 📁 Project Structure

```
NeuroRisk_Ultra/
├── app.py                  # Main Streamlit application
├── requirements.txt
├── README.md
├── alzheimer_dataset.csv
├── .gitignore
└── models/
    ├── lr_model.pkl
    ├── scaler.pkl
    ├── feature_names.pkl
    ├── model_results.pkl
    └── simple_results.pkl
```

---

## ⚠️ Disclaimer

For **educational and research purposes only**.  
This is **not** a medical device and must never be used for real clinical diagnosis or treatment decisions.
