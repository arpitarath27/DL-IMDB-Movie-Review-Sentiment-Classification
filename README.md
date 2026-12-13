# **Movie Review Sentiment Classification**

## **1\. Project Overview**

Movie reviews contain valuable opinions about films, and automatically identifying their sentiment can help analyse large volumes of textual feedback.

This project uses Natural Language Processing (NLP), Machine Learning and Deep Learning techniques to classify movie reviews as positive or negative.

It focuses on text preprocessing, sequence preparation, model development, performance comparison and sentiment prediction.

## **2\. Project Objectives**

* Analyse the Stanford IMDB Movie Review Dataset.  
* Perform text cleaning and preprocessing.  
* Prepare training, validation and testing datasets.  
* Convert textual reviews into numerical representations.  
* Compare TF-IDF \+ Logistic Regression with LSTM, BiLSTM and GRU models.  
* Evaluate model performance using appropriate classification metrics.  
* Perform error analysis on the selected model.  
* Save and reload the final model for sentiment prediction.

## **3\. Dataset**

**Dataset:** Stanford IMDB Large Movie Review Dataset  
**Source:** Stanford AI Lab  
**Dataset Link:** [https\://ai.stanford.edu/\~amaas/data/sentiment/](https://ai.stanford.edu/~amaas/data/sentiment/)

The dataset contains movie reviews labelled as positive or negative.

**Dataset details:**

* Total reviews: 50,000  
* Training reviews: 25,000  
* Testing reviews: 25,000  
* Target labels: `0` and `1`  
* `0`: Negative sentiment  
* `1`: Positive sentiment

**Data preparation:**

* 99 same-label duplicate copies were removed.  
* 123 overlapping training copies were removed.  
* No conflicting-label duplicate groups were found.  
* Final training pool: 24,778 reviews.  
* Training set: 19,822 reviews.  
* Validation set: 4,956 reviews.  
* Official test set: 25,000 reviews.

Text preprocessing includes lowercasing, HTML removal, accent normalisation, punctuation and whitespace normalisation. Apostrophes, contractions, exclamation marks and question marks are preserved.

The dataset is not included in this repository. Refer to `data/README.md` for dataset information and preparation instructions.

## **4\. Technologies Used**

* Python  
* Google Colab  
* TensorFlow / Keras  
* Pandas  
* NumPy  
* Matplotlib  
* Scikit-learn  
* Joblib  
* Streamlit  
* Pytest

## **5\. Project Workflow**

1. Dataset loading and inspection.  
2. Text cleaning and preprocessing.  
3. Duplicate removal and training-test overlap handling.  
4. Training and validation splitting.  
5. Text vectorisation and sequence preparation.  
6. TF-IDF \+ Logistic Regression baseline development.  
7. LSTM, BiLSTM and GRU model development.  
8. Model training and validation.  
9. Model comparison and selection.  
10. Final evaluation on the official test dataset.  
11. Error analysis and sample sentiment predictions.  
12. Final model saving and reloading.

## **6\. Deep Learning Models**

### **TF-IDF \+ Logistic Regression**

Used as a traditional Machine Learning baseline for comparison with the neural network models. It uses unigram and bigram TF-IDF features.

### **Long Short-Term Memory (LSTM)**

A recurrent neural network architecture designed to learn sequential information and long-term dependencies in text.

### **Bidirectional LSTM (BiLSTM)**

Processes text sequences in both forward and backward directions to capture contextual information from both sides.

### **Gated Recurrent Unit (GRU)**

A recurrent neural network architecture that uses update and reset gates to learn sequential patterns with a comparatively simpler structure.

The neural network models use embedding layers, recurrent layers, dropout and dense layers for binary sentiment classification.

## **7\. Final Model Performance**

All four models were evaluated on the official held-out test dataset.

| Model | Accuracy | Precision | Recall | F1-score |
| :---- | :---- | :---- | :---- | :---- |
| TF-IDF \+ Logistic Regression | **90.47%** | 90.43% | 90.52% | **90.47%** |
| LSTM | 86.04% | 87.01% | 84.74% | 85.86% |
| BiLSTM | 85.47% | 82.89% | 89.39% | 86.02% |
| GRU | 86.42% | 85.41% | 87.86% | 86.62% |

The TF-IDF \+ Logistic Regression model achieved the highest test accuracy of 90.47% and was selected as the final model.

Among the deep learning models, GRU achieved the highest test accuracy of 86.42%.

These results demonstrate that the traditional baseline outperformed the recurrent neural network models in this experiment.

## **8\. Sentiment Prediction**

The selected model predicts the sentiment of a movie review and provides a positive-class probability.

**Example predictions:**

| Review | Predicted Sentiment |
| :---- | :---- |
| This movie was absolutely wonderful. The acting and story were amazing. | Positive |
| The film was boring and disappointing. I wasted my time watching it. | Negative |
| I loved the performances and the beautiful cinematography. | Positive |
| Terrible movie with a weak story and poor acting. | Negative |

The final model and its fitted TF-IDF vectoriser are saved together using Joblib for subsequent inference.

## **9\. Repository Structure**

```
DL-06-IMDB-Movie-Review-Sentiment-Classification/
│
├── README.md
├── requirements.txt
├── .gitignore
├── .env.example
├── app.py
│
├── data/
│   ├── README.md
│   └── processed/
│       ├── preprocessing_config.json
│       ├── train.csv
│       ├── val.csv
│       ├── test.csv
│       ├── vocabulary.json
│       ├── X_train.npy
│       ├── X_val.npy
│       ├── y_train.npy
│       └── y_val.npy
│
├── notebooks/
│   └── Copy of DL06_IMDB_Sentiment_Stage2.ipynb
│
├── src/
│   ├── __init__.py
│   └── preprocessing.py
│
├── tests/
│   └── test_preprocessing.py
│
├── models/
│   └── full/
│       ├── baseline_tfidf_logreg.joblib
│       ├── final_sentiment_model.joblib
│       ├── final_model_config.json
│       ├── selected_model.json
│       ├── validation_comparison.csv
│       ├── final_test_results.csv
│       ├── misclassified_reviews.csv
│       └── sample_predictions.csv
│
├── results/
│   └── figures/
│       ├── review_length_distribution.png
│       ├── tf-idf_plus_logreg_confusion_matrix.png
│       ├── lstm_confusion_matrix.png
│       ├── lstm_learning_curves.png
│       ├── bilstm_confusion_matrix.png
│       ├── bilstm_learning_curves.png
│       ├── gru_confusion_matrix.png
│       └── gru_learning_curves.png
│
└── reports/
    └── DL-06_Movie_Review_Sentiment_Classification_Project_Report.pdf

```

10\. How to Run

1. Clone or download this repository.  
2. Install the required Python dependencies.  
3. Download the Stanford IMDB dataset using the link provided above.  
4. Follow the instructions in `data/README.md` to prepare the dataset.  
5. Open the Jupyter notebook in Google Colab or Jupyter Notebook.  
6. Configure the project directory and dataset paths as required.  
7. Execute the notebook cells to reproduce preprocessing, training and evaluation.

The selected model is saved using Joblib and can be loaded for sentiment prediction.

**Note:** Training the recurrent neural network models may require GPU resources. Saved checkpoints are used to support training recovery and avoid unnecessary retraining.

## **11\. Limitations**

* Long reviews may be truncated due to the fixed maximum sequence length.  
* A limited vocabulary may result in uncommon words being treated as out-of-vocabulary tokens.  
* The neural network models showed signs of overfitting.  
* TF-IDF features do not fully capture context, sarcasm or mixed opinions.  
* The experiment uses movie reviews and may not generalise directly to other text domains.  
* The project has not been deployed as a production application or live prediction service.

## **12\. Future Improvements**

* Experiment with pretrained word embeddings.  
* Explore transformer-based architectures.  
* Improve the handling of sarcasm and context-dependent language.  
* Experiment with additional neural network architectures and hyperparameters.  
* Evaluate the models on additional review datasets.  
* Develop an interactive sentiment prediction application.

## **13\. References**

1. Maas, A. L. et al. (2011). *Learning Word Vectors for Sentiment Analysis.* ACL-HLT.  
2. Stanford AI Lab – Large Movie Review Dataset: [https\://ai.stanford.edu/\~amaas/data/sentiment/](https://ai.stanford.edu/~amaas/data/sentiment/)  
3. TensorFlow Documentation: [https\://www\.tensorflow.org/](https://www.tensorflow.org/)  
4. Keras Documentation: [https\://keras.io/](https://keras.io/)  
5. Scikit-learn Documentation: [https\://scikit-learn.org/](https://scikit-learn.org/)  
6. Hochreiter, S. and Schmidhuber, J. (1997). *Long Short-Term Memory.*  
7. Cho, K. et al. (2014). *Learning Phrase Representations using RNN Encoder–Decoder.*  
8. Schuster, M. and Paliwal, K. K. (1997). *Bidirectional Recurrent Neural Networks.*

---

**Project Category:** Deep Learning  
**Domain:** Natural Language Processing (NLP)  
**Internship:** BLEEP Education

&nbsp;