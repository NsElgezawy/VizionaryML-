# VizionaryML

> **"Your Data, Your Story"** — a desktop app that takes a dataset from raw upload to trained model, all from one window.

VizionaryML is an end-to-end data analysis and machine learning application built with **CustomTkinter**. Upload a CSV or Excel file, clean and preprocess it interactively, explore it with built-in visualizations, then train and evaluate classification and clustering models — without writing any code.

---

## ✨ Features

### 📂 Data Upload & Viewing
- Load **CSV** (`.csv`) and **Excel** (`.xlsx`) files
- Browse the dataset in a scrollable table
- Click any row to see its full details in a pop-up window

### 🧹 Interactive Preprocessing
- **Missing values (numerical):** mean / median / mode imputation, KNN imputer, iterative imputer
- **Missing values (categorical):** most-frequent or constant filling
- **Duplicates:** one-click duplicate row removal
- **Outliers:** Z-score and IQR based removal
- **Encoding:** one-hot, label, binary, and ordinal encoding for selected columns
- **Scaling:** Min-Max and Standard scaling
- **Skewness:** detect highly skewed columns and apply a log transform

### 📊 Visualization
Eleven built-in plot types, with before/after-processing comparison:

`Pie Chart` · `Bar Chart` · `Horizontal Bar Chart` · `Count Plot` · `Strip Plot` · `Histogram` · `Box Plot` · `KDE Plot` · `Scatter Plot` · `Pair Plot` · `Correlation Heatmap`

### 🤖 Machine Learning
Train and evaluate models directly on the processed data:

- **Classifiers:** Decision Tree, K-Nearest Neighbors, SVM, Gaussian Naive Bayes, Random Forest
- **Clustering:** K-Means
- **Evaluation:** accuracy, precision, recall, F1-score, confusion matrix, and cross-validation

---

## 🛠️ Tech Stack

| Layer | Technology |
|---|---|
| **GUI** | CustomTkinter (Tkinter) |
| **Data handling** | Pandas, NumPy, SciPy |
| **Visualization** | Matplotlib, Seaborn |
| **Machine learning** | Scikit-Learn, Category Encoders |
| **Images** | Pillow |

---

## 📁 Project Structure

```
VizionaryML-/
├── Codes/
│   └── Project.py      # Main application (UI + logic)
├── images/             # App images
├── requirements.txt    # Python dependencies
└── README.md
```

---

## 🚀 Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/NsElgezawy/VizionaryML-.git
cd VizionaryML-
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Run the app

Run the app (it resolves its `images/` folder relative to the repository, so any working directory works):

```bash
python Codes/Project.py
```

Then click **Upload data**, choose a CSV or Excel file, and work through the **Processing**, **Visualization**, and **ML Model** tabs.

---

## 📄 License

This project is licensed under the terms in the [LICENSE](LICENSE) file.
