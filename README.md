📊 Social Media Sentiment Analysis Dashboard

🚀 Overview

This project is a Machine Learning-powered dashboard that analyzes social media text (comments, reviews, posts) and classifies them into:

- 😊 Positive
- 😡 Negative
- 😐 Neutral

It simulates how companies analyze customer opinions in real time to improve products, services, and brand perception.

---

🎯 Problem Statement

Organizations receive massive amounts of user-generated content from social media and review platforms. Manually analyzing this data is inefficient and time-consuming.

This project automates sentiment detection using Natural Language Processing (NLP) and Machine Learning.

---

💼 Industry Relevance

This system can be used by:

- E-commerce → Product reviews
- Food delivery apps → Customer feedback
- Streaming platforms → Content reactions
- Banks & startups → Complaint monitoring
- Marketing teams → Campaign performance

---

⚙️ Tech Stack

- Language: Python
- Libraries: Pandas, NumPy, Scikit-learn, NLTK
- NLP: TF-IDF, Text Cleaning
- Model: Multinomial Naive Bayes
- Visualization: Matplotlib, Seaborn
- Dashboard: Streamlit

---

🧠 Project Workflow

Raw Text Data
      ↓
Text Cleaning
      ↓
Preprocessing
      ↓
TF-IDF Feature Extraction
      ↓
Machine Learning Model
      ↓
Sentiment Prediction
      ↓
Streamlit Dashboard
      ↓
Insights & Visualization

---

🏗️ Project Structure

Social-Media-Sentiment-Analysis-Dashboard/
│
├── data/
│   └── sentiment_data.csv
│
├── src/
│   ├── preprocess.py
│   ├── train.py
│   ├── predict.py
│
├── models/
│   ├── model.pkl
│   └── vectorizer.pkl
│
├── app/
│   └── app.py
│
├── outputs/                      ← IMPORTANT (generated results)
│   ├── confusion_matrix.png
│   └── sentiment_distribution.png
│
├── images/
│   └── dashboard.png
│
├── requirements.txt
├── .gitignore
└── README.md

---

⚡ Installation & Setup

1️⃣ Clone the repository

git clone https://github.com/archanas-gif/social-media-sentiment-analysis-dashboard
cd social-media-sentiment-analysis-dashboard

2️⃣ Create virtual environment

Windows

python -m venv venv
venv\Scripts\activate

Mac/Linux

python3 -m venv venv
source venv/bin/activate

3️⃣ Install dependencies

pip install -r requirements.txt

---

▶️ How to Run

🔹 Train the model (generates outputs)

python src/train.py

🔹 Run the dashboard

streamlit run app/app.py

---

📊 Outputs (Generated Automatically)

After running "train.py", the following files will be created inside the "outputs/" folder:

- 📌 "confusion_matrix.png" → Model performance visualization
- 📌 "sentiment_distribution.png" → Dataset sentiment analysis

---

📈 Results

- Model successfully classifies sentiment into three categories
- Improved performance using TF-IDF + Naive Bayes
- Automatically generates output visualizations
- Handles real-world text inputs effectively

---

🧪 Sample Prediction

Input:

I absolutely love this product, it works perfectly

Output:

😊 Positive

---

📚 Learning Outcomes

- NLP preprocessing techniques
- Feature extraction using TF-IDF
- Machine Learning model training & evaluation
- Confusion matrix and visualization generation
- Streamlit dashboard development
- Industry-style project structuring

---

👨‍💻 Author
Archana
---

🌟 Future Improvements

- Real-time social media API integration
- Deep learning models (BERT)
- Word cloud visualization
- Sentiment trend analysis
- Live streaming dashboard

---

⭐ If you like this project, give it a star!