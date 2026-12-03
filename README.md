# supervised-machine-learning-full-examples

This repository contains notebooks with full analysis and machine learning process for different types of datasets including: prices prediction, numeric and categorical data classification and natural language text classification.

## Notebooks

- 🚢 [Numeric classification - Titanic survival](notebooks/numeric_classification_titanic_survive.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mzarnecki/supervised-machine-learning-full-examples/blob/main/notebooks/numeric_classification_titanic_survive.ipynb)  
  Presents a full classification workflow for predicting Titanic passenger survival using multiple machine learning models such as decision trees, logistic regression, SVM, random forest, KNN, Naive Bayes, and neural networks.

- 📈 [Numeric forecasting - Google stock price](notebooks/numeric_prognose_google_stock_price.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mzarnecki/supervised-machine-learning-full-examples/blob/main/notebooks/numeric_prognose_google_stock_price.ipynb)  
  Demonstrates stock price prediction using historical Google stock data, feature scaling, sequence generation, an LSTM neural network, and regression metrics.

- 🏠 [Numeric regression - House prices](notebooks/numeric_regression_house_prices.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mzarnecki/supervised-machine-learning-full-examples/blob/main/notebooks/numeric_regression_house_prices.ipynb)  
  Walks through house price prediction with regression models, including data cleaning, categorical feature encoding, outlier removal, model comparison, model serialization, and hyperparameter tuning.

- 💬 [Text classification - Amazon reviews](notebooks/text_classification_amazon_reviews.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mzarnecki/supervised-machine-learning-full-examples/blob/main/notebooks/text_classification_amazon_reviews.ipynb)  
  Covers sentiment analysis for Amazon reviews, including text preprocessing, TF-IDF vectorization, model training, and comparison of classical machine learning and neural network approaches.

- 🤖 [Text classification - Bot protection](notebooks/text_classification_bot_protection.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mzarnecki/supervised-machine-learning-full-examples/blob/main/notebooks/text_classification_bot_protection.ipynb)  
  Builds a bot-detection classifier from User-Agent strings using text normalization, TF-IDF features, and a Random Forest classifier.

- 🚦 [Image classification - Road signs](notebooks/image_classification_road_sign.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mzarnecki/supervised-machine-learning-full-examples/blob/main/notebooks/image_classification_road_sign.ipynb)  
  Demonstrates an image classification workflow for detecting road signs, including image loading, data analysis, augmentation, model training, and evaluation.

- 🔢 [Image classification - MNIST digits](notebooks/image_digit_classification_mnist.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mzarnecki/supervised-machine-learning-full-examples/blob/main/notebooks/image_digit_classification_mnist.ipynb)  
  Shows how to classify handwritten MNIST digits using PyTorch, with experiment tracking and model logging using MLflow.


## Run in Google Colab (easiest)
Click the **Open in Colab** badge next to a notebook, then run all cells (`Runtime -> Run all`).
The first code cell of every notebook does the setup automatically when it runs in Colab:
- clones this repository (code and the small datasets stored in `data/`),
- installs dependencies from `requirements.txt`,
- downloads datasets not stored in the repository:
  - Titanic and House prices from Kaggle (with `kagglehub`, no Kaggle account needed). If the download fails, the cell prints a link: download the CSV manually and upload it to `supervised-machine-learning-full-examples/data/` using the Colab Files panel.
  - Amazon reviews corpus and fastText `wiki-news-300d-1M.vec` word vectors (~680 MB download, takes a few minutes).

Notes: models trained in Colab are saved in the Colab session only and are lost when the runtime is closed. The TensorFlow/PyTorch notebooks run faster with a GPU runtime (`Runtime -> Change runtime type`).

## Run locally
```
git clone https://github.com/mzarnecki/supervised-machine-learning-full-examples.git
cd supervised-machine-learning-full-examples
pip install -r requirements.txt
jupyter notebook notebooks/
```
Missing datasets are downloaded by the first code cell of each notebook (same as in Colab).
