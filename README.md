# AI-Based Fake News Detection: Why 99.9% Accuracy Can Be Misleading

A learning project that builds fake news classifiers at four levels (TF-IDF, NLP, transformers, multilingual) and then tests whether the models actually understand claims. They don't: they learn writing style.

## Key finding

| Test | Result |
|---|---|
| In-dataset accuracy (ISOT, XLM-RoBERTa) | ~99.9% |
| Style-swapped test set (20 sentences, English + Tamil) | 50% (chance level) |

On the style-swapped test, every formal-sounding sentence was predicted **Real** and every sensational sentence was predicted **Fake**, regardless of the actual claim.

| Input | Truth | Model |
|---|---|---|
| "The Ministry of Health announced on Tuesday that drinking lemon water daily completely prevents all types of cancer..." | Fake | Real (100%) |
| "WOW!!! Heavy rain floods Kalutara, thousands affected, see the shocking photos below!!!" | Real | Fake (100%) |

![Formal fake predicted Real](screenshots/formal_fake_real.png)
![Sensational real predicted Fake](screenshots/sensational_real_fake.png)

## What I built

| Level | Approach | Result |
|---|---|---|
| 1 | TF-IDF + Logistic Regression | 98.57% accuracy |
| 2 | NLP cleaning, 4 models compared (Linear SVM best) | 99.22% accuracy (SVM) |
| 3 | DistilBERT fine-tuning (8,000-sample subset) | 99.75 to 99.88% |
| 4 | XLM-RoBERTa (multilingual) + LIME explainability | 99.94% accuracy |

Extra experiments:
- **Leakage check:** 79 of 1,600 test articles also appeared in training. Removing them still gave 100%, so duplicates were not the main cause.
- **LIME:** words like "bank" and "confirmed" pushed predictions toward Real, while suspicious claim words (e.g. "frozen", "deposits") did not push toward Fake. A frequency check showed these words appear more often in real ISOT articles.
- **Style-balanced augmentation:** adding formal fake and sensational real examples removed the style shortcut, but the model then predicted Real for 19 of 20 test sentences (accuracy 0.55). It still does not verify claims.

## Demo

A Gradio demo (English and Tamil input) is in `app.py`. Hugging Face Space: _coming soon_

## Limitations (honest notes)

- The 20-sentence test set was **written by me** for this study, not collected from real news sites. It is small and adversarial by design.
- Training data is ISOT (US politics, 2016-2017), so source and topic bias is expected.
- DistilBERT used 8,000 samples while the SVM used the full dataset, so that comparison is not apples-to-apples.
- LIME explanations are noisy for lower-ranked words and were checked on a few sentences only.
- A text-only classifier cannot verify facts. That needs external evidence.
- Tamil was tested zero-shot with synthetic sentences. Sinhala is not tested yet.

## Roadmap

- [ ] Test set from real articles (Ada Derana, Virakesari, Newsfirst) and real fact-checks
- [ ] Sinhala test rows
- [ ] Hugging Face Spaces deployment
- [ ] Multi-source training data
- [ ] Evidence retrieval for claim verification

## Tech stack

Python, pandas, scikit-learn, NLTK, Hugging Face Transformers, PyTorch, LIME, Gradio, Google Colab.

## Dataset

[Fake and Real News Dataset (ISOT)](https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset) by Clément Bisaillon, on Kaggle.

## How to run

1. Open `PROJECT_01.ipynb` in Google Colab (T4 GPU recommended for training).
2. Run the cells in order.
3. The trained model is not stored in this repo (about 1 GB). It will be on Hugging Face.

## Author

Sajidha Farvin (Saaji), BAIT student, aspiring AI/ML Engineer.