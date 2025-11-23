# 📨 SMS Spam Detector

A Machine Learning web application that detects whether an SMS message is **Spam** or **Ham** (legitimate) with 98% accuracy.

![Python](https://img.shields.io/badge/Python-3.11-blue)
![Framework](https://img.shields.io/badge/Framework-Streamlit-red)
![ML](https://img.shields.io/badge/Library-Scikit_Learn-orange)

## 📄 Overview
This project uses Natural Language Processing (NLP) techniques to preprocess text data and a **Multinomial Naive Bayes** classifier to predict spam. The model is deployed using a user-friendly **Streamlit** web interface.

## 🛠️ Technologies Used
* **Python**: Core programming language.
* **Pandas**: Data manipulation and analysis.
* **Scikit-Learn**: Machine Learning (TF-IDF Vectorization, Naive Bayes).
* **NLTK**: Text preprocessing (Tokenization, Stopwords, Lemmatization).
* **Streamlit**: Web application framework.

## 🚀 How to Run Locally

1.  **Clone the repository**
    ```bash
    git clone [https://github.com/subhu6371/spam-sms-detector.git](https://github.com/subhu6371/spam-sms-detector.git)
    cd spam-sms-detector
    ```

2.  **Install dependencies**
    ```bash
    pip install -r requirements.txt
    ```

3.  **Run the App**
    ```bash
    streamlit run app.py
    ```

## 📊 Model Pipeline
1.  **Data Loading**: Loaded the SMS Spam Collection dataset.
2.  **Text Preprocessing**:
    * Lowercasing
    * Removing special characters
    * Tokenization
    * Removing Stopwords
    * Lemmatization
3.  **Vectorization**: Used TF-IDF (Term Frequency-Inverse Document Frequency) to convert text to numbers.
4.  **Modeling**: Trained a Multinomial Naive Bayes model.
5.  **Evaluation**: Achieved ~98% Accuracy on test data.

## 📷 Screenshots
*(You can upload a screenshot of your app here later)*

## 🔮 Future Improvements
* Add deep learning (LSTM) for better context understanding.
* Deploy the app to the cloud (Streamlit Cloud or AWS).
