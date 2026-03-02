# 🔬 Breast Cancer Wisconsin Dataset — Binary Classification using Logistic Regression

> **Medical ML — Distinguishing Malignant vs Benign Tumors with High Precision**

[![Python](https://img.shields.io/badge/Python-3.x-blue?logo=python)](https://python.org)
[![Scikit-learn](https://img.shields.io/badge/Scikit--learn-ML-orange?logo=scikit-learn)](https://scikit-learn.org)
[![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-orange?logo=jupyter)](https://jupyter.org)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1sHnImSNTeq58t_K9yPDhQ8-V6xFOiqQ_?usp=sharing)

---

## 📌 Project Overview

This project builds a **binary classification model** using the **Wisconsin Breast Cancer Dataset** to distinguish between **malignant (cancerous)** and **benign (non-cancerous)** tumors. Using Logistic Regression with StandardScaler normalization, the model achieves **~97% accuracy** — demonstrating that a simple, interpretable ML model can be highly effective in critical medical diagnosis tasks.

Precision and recall are both high across both classes — making this model **clinically meaningful**, not just statistically accurate.

---

## 🎯 Business / Clinical Problem

Early and accurate breast cancer diagnosis is critical — misclassification has life-or-death consequences:

- **False Negative (malignant predicted as benign)** → Patient misses treatment ❌ Most dangerous
- **False Positive (benign predicted as malignant)** → Unnecessary stress & procedures ❌

This model minimizes both types of errors — achieving high **precision AND recall** across both classes, making it suitable for early detection support systems.

---

## 📊 Key Results

| Metric | Value |
|---|---|
| **Model** | Logistic Regression |
| **Accuracy** | **~97%** |
| **Precision** | High (both classes) |
| **Recall** | High (both classes) |
| **Train-Test Split** | 80% / 20% |
| **Scaling** | StandardScaler |

> ✅ Very few misclassifications — both malignant and benign cases are well identified

---

## 🗂️ Project Pipeline

```
Raw Data (data.csv — Wisconsin Breast Cancer Dataset)
     │
     ▼
1. Data Inspection      → shape, dtypes, nulls, duplicates
     │
     ▼
2. Data Cleaning        → drop irrelevant column ('Unnamed: 32')
     │
     ▼
3. Feature / Target     → X = all features, y = diagnosis (M/B)
     │
     ▼
4. Train-Test Split     → 80% train / 20% test (random_state=42)
     │
     ▼
5. Feature Scaling      → StandardScaler (fit on train, transform both)
     │
     ▼
6. Model Training       → Logistic Regression (max_iter=1000)
     │
     ▼
7. Prediction           → predict on scaled test set
     │
     ▼
8. Evaluation           → Accuracy, Confusion Matrix, Classification Report
     │
     ▼
9. Visualization        → Confusion Matrix heatmap (Seaborn)
```

---

## 📂 Dataset

- **Source:** Wisconsin Breast Cancer Dataset (`data.csv`)
- **Records:** 569 patient samples
- **Features:** 30 numeric features (radius, texture, perimeter, area, smoothness, etc.)
- **Target Variable:** `diagnosis` — M (Malignant) / B (Benign)

| Class | Label | Description |
|---|---|---|
| **M** | Malignant | Cancerous tumor — requires treatment |
| **B** | Benign | Non-cancerous — no immediate risk |

> **Dropped:** `Unnamed: 32` — empty column with no data

---

## ⚙️ Data Preprocessing

```python
# Drop irrelevant column
df = df.drop(columns=['Unnamed: 32'])

# Feature / Target split
X = df.drop('diagnosis', axis=1)
y = df['diagnosis']

# Train-Test Split (80/20)
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Feature Scaling
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)  # transform only — no data leakage
```

> ⚠️ **Important:** Scaler is fit on training data only and applied to test data — preventing data leakage.

---

## 🤖 Model Training

```python
from sklearn.linear_model import LogisticRegression

model = LogisticRegression(max_iter=1000, random_state=42)
model.fit(X_train_scaled, y_train)
```

---

## 📈 Model Evaluation

```python
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

y_pred = model.predict(X_test_scaled)

accuracy = accuracy_score(y_test, y_pred)
cm = confusion_matrix(y_test, y_pred)
cr = classification_report(y_test, y_pred)

print("Accuracy:", accuracy)
print("Confusion Matrix:\n", cm)
print("Classification Report:\n", cr)
```

### Confusion Matrix Heatmap

```python
import seaborn as sns
import matplotlib.pyplot as plt

plt.figure(figsize=(6,4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.title("Logistic Regression - Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()
```

---

## 💡 Key Insights

- ✅ **~97% accuracy** — Logistic Regression is highly effective for this medical classification task
- 🔍 **Very few misclassifications** — both malignant and benign tumors are identified reliably
- 🏥 **High precision & recall** across both classes — critical for medical use cases where both false positives and false negatives carry consequences
- ⚡ **Simple model, powerful results** — interpretable Logistic Regression outperforms complex models on structured medical data
- 📏 **StandardScaler is essential** — 30 features have vastly different scales; normalization ensures fair model training

---

## 🛠️ Tech Stack

| Tool | Purpose |
|---|---|
| **Python** | Core programming |
| **Pandas & NumPy** | Data manipulation |
| **Scikit-learn** | Logistic Regression, StandardScaler, metrics |
| **Matplotlib & Seaborn** | Confusion matrix heatmap |
| **Google Colab** | Development environment |

---

## 🚀 How to Run

**Option 1 — Google Colab (Recommended)**

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1sHnImSNTeq58t_K9yPDhQ8-V6xFOiqQ_?usp=sharing)

**Option 2 — Run Locally**

```bash
# Clone the repo
git clone https://github.com/shreevarsha866/Breast-Cancer-Wisconsin-Dataset-using-Model-training-

# Install dependencies
pip install pandas numpy matplotlib seaborn scikit-learn

# Run the notebook
jupyter notebook Breast_Cancer_Wisconsin_Dataset.ipynb
```

---

## 📁 Repository Structure

```
📦 Breast-Cancer-Wisconsin-Dataset-using-Model-training
 ┣ 📓 Breast_Cancer_Wisconsin_Dataset.ipynb  ← Main notebook
 ┣ 📄 data.csv                               ← Wisconsin dataset
 ┗ 📖 README.md
```

---

## 💡 Conclusion

- Logistic Regression with proper feature scaling achieves **~97% accuracy** on the Wisconsin Breast Cancer dataset
- **StandardScaler** is critical — without it, features with large magnitudes dominate the model
- **High precision and recall** on both classes makes this model reliable for medical screening support
- Simple, interpretable models can outperform complex ones when the dataset is well-structured and clean

---

## 🔮 Future Work

- Compare with **SVM, Random Forest, XGBoost** for performance benchmarking
- Apply **cross-validation** for more robust evaluation
- Perform **feature selection** to identify the top 10 most predictive tumor attributes
- Deploy as a **clinical screening web app** using Streamlit or FastAPI

---

## 👩‍💻 Author

**Shreevarsha S**
Data Science Professional | ML & NLP Enthusiast

[![Portfolio](https://img.shields.io/badge/Portfolio-Visit-7b6ef6?logo=globe)](https://shreevarsha866.github.io/Shreevarsha_Portfolio)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-Connect-blue?logo=linkedin)](https://www.linkedin.com/in/s-shreevarsha-503887218/)
[![GitHub](https://img.shields.io/badge/GitHub-Follow-black?logo=github)](https://github.com/shreevarsha866)
[![Email](https://img.shields.io/badge/Email-Contact-red?logo=gmail)](mailto:varshashree866@gmail.com)

---

*⭐ If you found this project helpful, please give it a star!*
