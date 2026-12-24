#  Fake News Detector

A Streamlit app that classifies English news articles as **likely real** or **likely fake**, from a link or pasted text.

**Live app:** https://fake-news-detection-ml-bg.streamlit.app/

## Features
- Analyze an article by URL or by pasting its headline and text
- See the model's confidence for each class
- Check the text extracted from a link

## Model
- **Method:** TF-IDF (single words and word pairs) + Logistic Regression (scikit-learn)
- **Dataset:** Fake and Real News Dataset from Kaggle (`Fake.csv`, `True.csv`)
- **Data:** 44,898 articles, 39,103 after removing duplicates
- **Split:** 80% training, 20% testing, stratified

## Test results (7,821 articles)

| Class | Precision | Recall | F1-score |
|---|---|---|---|
| Fake | 99.41% | 98.21% | 98.81% |
| Real | 98.51% | 99.50% | 99.00% |

**Accuracy:** 98.91%

## Limitations
- It learns writing patterns and **does not check facts**.
- Test scores come from a random split of one dataset. Accuracy on new sources is likely to be lower.
- Many real articles in the dataset are from Reuters, so the model may rely on source style.
- Some websites block text extraction or use paywalls.

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```
Use Python 3.12.

## Project files
| File | Purpose |
|---|---|
| `app.py` | Streamlit app |
| `fake_news_model.joblib` | Trained model |
| `requirements.txt` | Dependencies |
| `.streamlit/config.toml` | Light theme |
| `Fake_News_Detection.ipynb` | Data cleaning, training and evaluation |
