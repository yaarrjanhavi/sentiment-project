# Sentiment Analysis – IMDb Reviews (NLP)

This project is an end‑to‑end Sentiment Analysis system that predicts whether a movie review is **positive** or **negative** using NLP and machine learning.  
It includes data preprocessing, model training, an API, and a simple browser UI for live predictions.

---

## Project Overview

- **Dataset**: IMDb movie reviews with labels `0 = negative`, `1 = positive`.  
- **Goal**: Classify each review as **positive** or **negative**.  
- **Tech stack**: Python, scikit‑learn, NLTK, Flask, HTML/CSS/JS.

---

## Features

- Text cleaning and preprocessing (lowercasing, noise removal, stopword removal, lemmatization).  
- TF‑IDF vectorization to convert text into numerical features.  
- Logistic Regression sentiment classifier with evaluation metrics (accuracy, precision, recall, F1‑score, confusion matrix).  
- Exported model as a `.pkl` file that can be loaded anywhere.  
- Flask API with `/predict` endpoint for sentiment predictions.  
- Simple web interface where users can type a review and see the predicted sentiment in real time.

---

## Project Structure

```
sentiment-project/
│
├─ data/
│ └─ imdb_reviews.csv # IMDb dataset (text, label 0/1)
│
├─ models/
│ └─ sentiment_model.pkl # Saved trained model
│
├─ src/
│ ├─ init.py
│ ├─ preprocess.py # Cleaning & preprocessing functions
│ └─ train_model.py # Training, evaluation, model export
│
├─ api/
│ ├─ app.py # Flask API + routes
│ └─ templates/
│ └─ index.html # Browser UI for predictions
│
├─ venv/ # Virtual environment (optional, not committed)
├─ requirements.txt
└─ README.md
```

---

## Setup and Installation

### 1. Clone the repository
```
git clone https://github.com/yaarrjanhavi/sentiment-project.git
cd sentiment-project
```

### 2. Create and activate virtual environment
```
python -m venv venv

Windows
venv\Scripts\activate

macOS / Linux
source venv/bin/activate
```

### 3. Install dependencies
```
pip install -r requirements.txt
```

### 4. Add the dataset

Place your IMDb CSV file in `data/imdb_reviews.csv`.

Required columns:

- `text` – the review text  
- `label` – numeric sentiment (`0` or `1`)

---

## Training the Model

Run the training script from the project root:
```
python -m src.train_model
```

This will:

- Load and preprocess the IMDb reviews.  
- Vectorize text using TF‑IDF.  
- Train a Logistic Regression classifier.  
- Print a classification report and confusion matrix in the terminal.  
- Save the trained pipeline to `models/sentiment_model.pkl`.

---

## Running the API

Start the Flask server:
```
python -m api.app
```

Available endpoints:

- `GET /` – returns the HTML page with the Sentiment Checker UI.  
- `POST /predict` – accepts JSON with a `text` field and returns the predicted sentiment.

Example request (PowerShell):
```
Invoke-WebRequest -Uri "http://127.0.0.1:5000/predict"
-Method POST -Headers @{ "Content-Type" = "application/json" }
-Body '{ "text": "The movie was amazing!" }'
```

Example JSON response:
```
{
"text": "The movie was amazing!",
"sentiment": "positive"
}
```

---

## Using the Browser UI

1. Ensure the Flask server is running.  
2. Open a browser and go to:
```
http://127.0.0.1:5000/
```

3. Type any movie review (e.g., `I really liked this movie`) into the text area.  
4. Click **Check Sentiment** to see whether the model predicts **positive** or **negative**.

---

## Notes and Limitations

- The model is trained on IMDb reviews, so it works best on full review‑style sentences rather than very short phrases.  
- Some short or ambiguous texts may still be misclassified; these are discussed as limitations and future improvement areas.

---

## Future Improvements

- Add a neutral class (three‑way classification: positive / negative / neutral) using a dataset that includes neutral labels.  
- Experiment with advanced models such as LSTM/Bi‑LSTM, GRU, or transformer‑based models.  
- Deploy the API and UI to a cloud platform for public access.
