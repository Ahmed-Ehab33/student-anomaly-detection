# 🎓 Student Anomaly Detection

Detecting unusual student performance patterns using **Unsupervised Machine Learning** — One-Class SVM vs Isolation Forest.

---

## 📌 Problem Statement

Not all students who study hard perform well — and not all who perform well studied hard.  
This project identifies **anomalous students** whose exam scores don't match their expected behavior based on study hours, sleep, attendance, and previous scores.

---

## 📊 Dataset

| Feature | Description |
|---|---|
| `hours_studied` | Hours spent studying |
| `sleep_hours` | Average sleep hours |
| `attendance_percent` | Attendance percentage |
| `previous_scores` | Previous exam scores |
| `exam_score` | Final exam score (target) |

- **200 students**
- No labeled anomalies → Unsupervised approach required

---

## 🔍 Approach

Since there are **no labeled anomalies**, supervised learning can't be used directly.  
Two unsupervised anomaly detection algorithms were compared:

| Model | How it works |
|---|---|
| **One-Class SVM** | Learns a decision boundary around normal data using RBF kernel |
| **Isolation Forest** | Isolates anomalies by randomly partitioning the feature space |

---

## ⚙️ Pipeline

```
Raw Data → Drop student_id → StandardScaler → One-Class SVM & Isolation Forest → Compare with Silhouette Score → Visualize
```

---

## 📈 Results

| Model | Silhouette Score | Anomalies Detected |
|---|---|---|
| One-Class SVM (nu=0.1) | measured at runtime | ~10% |
| Isolation Forest (contamination=0.05) | measured at runtime | ~5% |

> Models are compared using **Silhouette Score** — measures how well anomalies are separated from normal points.

---

## 🛠️ Tech Stack

![Python](https://img.shields.io/badge/Python-3.10-blue)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.x-orange)
![Pandas](https://img.shields.io/badge/Pandas-2.x-green)
![Matplotlib](https://img.shields.io/badge/Matplotlib-3.x-red)
![Seaborn](https://img.shields.io/badge/Seaborn-0.13-purple)

- **Anomaly Detection:** One-Class SVM, Isolation Forest
- **Evaluation:** Silhouette Score
- **Visualization:** Scatter plots, Pie charts, Correlation Heatmap, Boxplots

---

## 📁 Project Structure

```
student-anomaly-detection/
│
├── student_exam_scores.csv       # Dataset
├── anomaly_detection.ipynb       # Main notebook
└── README.md
```

---

## 🚀 How to Run

```bash
# Clone the repo
git clone https://github.com/Ahmed-Ehab33/student-anomaly-detection
cd student-anomaly-detection

# Install dependencies
pip install pandas numpy scikit-learn matplotlib seaborn

# Run the notebook
jupyter notebook anomaly_detection.ipynb
```

---

## 💡 Key Learnings

- Applied **unsupervised learning** to a real-world style problem with no labels
- Understood the difference between **density-based** (One-Class SVM) and **tree-based** (Isolation Forest) anomaly detection
- Used **Silhouette Score** as a model comparison metric in unsupervised settings
- Practiced feature scaling and visualization for anomaly interpretation

---

## 👤 Author

**Ahmed Ehab** — AI Specialization Student  
[![GitHub](https://img.shields.io/badge/GitHub-Ahmed--Ehab33-black)](https://github.com/Ahmed-Ehab33)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-Ahmed%20Ehab-blue)](https://linkedin.com/in/ahmed-ehab-059a872b7)
