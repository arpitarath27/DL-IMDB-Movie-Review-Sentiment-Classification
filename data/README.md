# **Dataset Documentation**

## **1\. Dataset Overview**

This project uses the **Stanford IMDB Large Movie Review Dataset**, a collection of movie reviews labelled as either positive or negative.

* **Source:** Stanford AI Lab  
* **Dataset:** IMDB Large Movie Review Dataset  
* **Total Original Reviews:** 50,000  
* **Training Set:** 25,000 reviews  
* **Testing Set:** 25,000 reviews  
* **Classes:** Positive and Negative

Dataset link: [https\://ai.stanford.edu/\~amaas/data/sentiment/](https://ai.stanford.edu/~amaas/data/sentiment/)

## **2\. Dataset Structure**

The original dataset provides separate training and testing folders, each containing positive and negative movie reviews.

The project uses the official test set for final evaluation. The original training data is cleaned, deduplicated, and divided into training and validation subsets.

## **3\. Data Cleaning and Preprocessing**

The following preprocessing steps were applied:

* Removed duplicate reviews and overlapping copies.  
* Converted text to lowercase.  
* Removed HTML tags.  
* Normalised accented characters.  
* Normalised punctuation and whitespace.  
* Preserved apostrophes, contractions, exclamation marks, and question marks.

The cleaned training pool contains 24,778 reviews.

It is divided into:

* Training: 19,822 reviews  
* Validation: 4,956 reviews  
* Official Test: 25,000 reviews

## **4\. Processed Data Files**

The `processed/` directory contains the generated datasets and preprocessing artefacts.

| File | Description |
| :---- | :---- |
| `train.csv` | Training reviews and sentiment labels |
| `val.csv` | Validation reviews and sentiment labels |
| `test.csv` | Official test reviews and sentiment labels |
| `preprocessing_config.json` | Preprocessing configuration |
| `vocabulary.json` | Vocabulary information |
| `X_train.npy` | Training token sequences |
| `X_val.npy` | Validation token sequences |
| `y_train.npy` | Training labels |
| `y_val.npy` | Validation labels |

## **5\. Data Splitting**

The training data was divided into training and validation sets using an 80:20 split after cleaning and deduplication.

The official test set was kept separate and was not used during model training or validation.

This separation helps evaluate model performance on unseen reviews.

## **6\. Reproducibility Notes**

* The original dataset can be downloaded from the official Stanford source.  
* Processed files are generated through the project notebook.  
* The preprocessing configuration and vocabulary are saved to support reproducibility.  
* The original dataset and generated files should retain their respective train, validation, and test separation.

## **7\. Data Usage**

The dataset is intended for educational and research purposes. Refer to the original Stanford dataset source for its usage conditions and further details.

&nbsp;