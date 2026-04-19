# 🎥 YouTube-Style Video Recommendation System

### Using PySpark & Deep Neural Networks

---

## 📌 Project Overview

This project implements a **YouTube-style personalized video recommendation system** using:

* **PySpark** for scalable data processing
* **Deep Learning (Neural Collaborative Filtering)**
* **Embedding Layers** for user and video representation
* **Streamlit** for interactive web interface

The system recommends videos based on **user behavior patterns**, mimicking real-world platforms like YouTube and Netflix.

---

## 🎯 Objectives

* Build a **personalized recommendation system**
* Use **big data processing (PySpark)**
* Implement **deep learning with embeddings**
* Create a **user-friendly web interface**
* Demonstrate **real-world AI system design**

---

## 🧠 Key Concepts Used

* Recommender Systems
* Neural Collaborative Filtering
* Embeddings (User & Item)
* Deep Neural Networks (DNN)
* Feature Engineering
* Big Data Processing (PySpark)

---

## 🏗️ System Architecture

1. Data Collection
2. Data Processing using PySpark
3. Feature Engineering
4. Model Training (Deep Learning)
5. Model Deployment (Streamlit)
6. User Interaction & Recommendation

---

## ⚙️ Technologies Used

| Technology         | Purpose             |
| ------------------ | ------------------- |
| Python             | Core programming    |
| PySpark            | Big data processing |
| TensorFlow / Keras | Deep learning model |
| Pandas / NumPy     | Data manipulation   |
| Streamlit          | Web UI              |
| Scikit-learn       | Encoding            |

---

## 📊 Dataset

* Source: Kaggle YouTube Dataset
* Features used:

  * video_id
  * category_id
  * views
  * likes
  * comment_count

👉 Since user data was not available, **user interactions were simulated**

---

## 🔄 Project Workflow

### 1️⃣ Data Processing (PySpark)

* Loaded large dataset
* Cleaned missing values
* Selected relevant columns

---

### 2️⃣ Feature Engineering

Created:

```text
engagement_score = (likes + comments) / views
```

---

### 3️⃣ User Simulation

Since dataset lacked users:

```text
Random user_id assigned to each interaction
```

---

### 4️⃣ Encoding

* User IDs → encoded
* Video IDs → encoded

---

### 5️⃣ Model Building

#### Architecture:

* User Embedding (50-dim)
* Video Embedding (50-dim)
* Concatenation
* Dense Layers (128 → 64)
* Output Layer (Sigmoid)

---

### 6️⃣ Training

* Loss: Binary Crossentropy
* Optimizer: Adam
* Output: Probability of user interaction

---

### 7️⃣ Recommendation Logic

```text
User → compared with all videos → ranked → top N recommended
```

---

### 8️⃣ Deployment (Streamlit)

* User selects ID
* Model predicts recommendations
* Results displayed in UI

---

## 🖥️ User Interface

Features:

* User selection dropdown
* Recommendation button
* Top video recommendations
* Clean card-style layout
* Sidebar with project info

---

## 🎯 Output Example

```
🎯 Recommendations for User 10:

1. Video ID: abc123 | Category: 24 | Views: 2,417,883  
2. Video ID: xyz456 | Category: 23 | Views: 3,191,434  
```

---

## 🚀 How to Run the Project

### 1. Clone Repository

```bash
git clone <your-repo-link>
cd youtube-recommendation-system
```

---

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

---

### 3. Run Application

```bash
streamlit run app.py
```

---
Note: Model and dataset files are not included due to size limitations.

## 📁 Project Structure

```
youtube-recommendation-system/
│
├── app.py
├── model.weights.h5
├── data.pkl
├── requirements.txt
└── README.md
```

---

## ⚠️ Challenges Faced

### 1. Missing User Data

* Problem: Dataset had no user information
* Solution: Simulated users using random assignment

---

### 2. Model Loading Errors

* Problem: TensorFlow version mismatch
* Solution: Used **model weights instead of full model**

---

### 3. Data Parsing Issues

* Problem: CSV formatting errors in PySpark
* Solution: Used proper parameters (`multiLine`, `quote`)

---

### 4. Duplicate Recommendations

* Problem: Same video repeated
* Solution: Removed duplicates using:

```python
drop_duplicates(subset="video_id")
```

---

### 5. Unbalanced Target

* Problem: Model predicting same output
* Solution: Balanced dataset using median threshold

---

## 🏆 Results

* Successfully built a **personalized recommendation system**
* Model predicts **user-video interaction probability**
* UI displays **real-time recommendations**
* System mimics **real-world recommendation engines**

---

## 🔥 Key Highlights

* Uses **Deep Neural Network (DNN)**
* Implements **Embedding-based recommendation**
* Handles **large data with PySpark**
* Provides **interactive UI**

---

## 📈 Future Improvements

* Add real user behavior data
* Include video thumbnails
* Improve recommendation accuracy
* Deploy on cloud (AWS / Render)
* Add real-time updates

---

## 💬 Conclusion

This project demonstrates how **deep learning and big data techniques** can be combined to build a **scalable and personalized recommendation system**. It highlights real-world AI system design and practical implementation skills.

---

## 👨‍💻 Author

**Mohanaprasanth R**
B.Tech Artificial Intelligence & Data Science

---

## ⭐ Acknowledgment

Inspired by recommendation systems used in:

* YouTube
* Netflix
* Amazon

---
