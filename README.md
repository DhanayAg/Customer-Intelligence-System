# 💳 Customer Intelligence System (Segmentation + Spending Prediction)

## 🚀 Project Overview

This project builds an end-to-end Machine Learning system to analyze customer behavior and generate actionable insights.

It performs:

* **Customer Segmentation** using clustering (K-Means)
* **Spending Prediction** using regression (Neural Network / MLP)

The system is deployed as an interactive **Streamlit web app** where users can input customer data and get real-time predictions.

---

## 📊 Problem Statement

Businesses need to:

* Identify high-value customers
* Understand customer behavior
* Predict future spending

This project solves these problems using data-driven techniques.

---

## 🧠 Approach

### 1. Data Preprocessing

* Removed missing Customer IDs
* Converted date columns
* Created new feature: **TotalPrice**

### 2. Feature Engineering (RFM Analysis)

* **Recency** → Days since last purchase
* **Frequency** → Number of purchases
* **Monetary** → Total spending

---

### 3. Customer Segmentation

* Applied **K-Means Clustering**
* Grouped customers into:

  * Low Value
  * Mid Value
  * High Value

---

### 4. Spending Prediction

* Built models:

  * Linear Regression (baseline)
  * Log-transformed regression (improved)
  * **Neural Network (MLPRegressor)**

---

## 📈 Results

| Model                  | R² Score       |
| ---------------------- | -------------- |
| Linear Regression      | ~0.34          |
| Linear (Log Transform) | ~0.46          |
| Neural Network (MLP)   | **~0.65–0.68** |

👉 Neural Network significantly improved performance, showing non-linear relationships in customer behavior.

---

## 🖥️ Streamlit Application

The app allows users to:

* Input customer details (Recency, Frequency)
* Predict:

  * Customer Segment
  * Expected Spending

---

## 🛠️ Tech Stack

* Python
* pandas, numpy
* scikit-learn
* Streamlit
* pickle

---

## 📂 Project Structure

```
Customer_Intelligence_Project/
│
├── app.py
├── train_model.py
├── scaler.pkl
├── kmeans.pkl
├── mlp_model.pkl
│
├── data/
│   └── Online Retail.xlsx
|
├── notebooks/
│   └── customer_segmentation.ipynb
│
└── README.md
```

---

## ⚙️ Installation & Setup

### 1. Clone Repository

```bash
git clone <your-repo-link>
cd Customer_Intelligence_Project
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Run Model Training (Optional)

```bash
python train_model.py
```

### 4. Run Streamlit App

```bash
streamlit run app.py
```

---

## 🎯 Key Highlights

* End-to-end ML pipeline (Data → Model → Deployment)
* Feature engineering using RFM analysis
* Model improvement using log transformation
* Neural Network implementation
* Interactive deployment with Streamlit

---

## 📌 Future Improvements

* Deploy app online (Streamlit Cloud)
* Add customer dashboards & visualizations
* Use more advanced models (XGBoost, Deep Learning)

---

## 👨‍💻 Author

**Dhanay Agarwal**

---

## ⭐ If you like this project, give it a star!
