# German Apartment Rental Price Prediction

## Project overview

This project applies supervised machine learning in Python to analyze the advertised base rent of apartments in Germany. The goal is to compare the performance of various regression algorithms with respect to predicting the base rent (in euros) based on location and apartment features.

## Dataset

The Apartment Rental Offers in Germany dataset is available from Kaggle: https://www.kaggle.com/datasets/corrieaar/apartment-rental-offers-in-germany/data. There are 49 variables and 268,850 records in this file. There are four data times: February 2020, October 2019, May 2019 and September 2018 in the CSV. Following some data cleaning, there are now 268,697 records. The response of interest is baseRent. The data is not used in this repository. Please download and unpackage the file immo\_data.csv from the original source.

## Project workflow

1. Load in and explore the data.
2. Explore for potential outliers, duplicates, and missing values.
3. Do an EDA and look at the data regarding the rentals.
4. Choose 20 predictors (13 categorical and 7 numeric).
5. Split 80% training and 20% testing using a random state of 42.
6. Use scikit-learn pipelines to encode, scale and impute the data.
7. Fit 5 different models, compare the results and look at the errors in the predictions.
8. Export the results of the comparison and the feature importance to CSV files..

## Models and evaluation

The following models are compared using mean absolute error (MAE), root mean squared error (RMSE) and R².

|Model|MAE (€)|RMSE (€)|R²|
|-|-:|-:|-:|
|Median baseline|309.200|518.485|-0.102|
|Ridge regression|288.294|717.440|-1.110|
|Gradient boosting|188.231|2868.497|-32.736|
|Decision tree|200.112|7731.858|-244.107|
|Random forest|203.830|8307.117|-281.937|

The median baseline has the lowest RMSE and gradient boosting has the lowest MAE. In this instance all five codes produce a negative R² value. A reliable rental price prediction system does not appear to be formed from these results. Extreme values need to be identified and addressed such as €9,999,999 of base rent in the training data.

## How to run

### Google Colab

1. Download and extract `immo\_data.csv` from the Kaggle dataset link.
2. Download `Ref\_Lovnesh\_B198(c5\_c8\_c9)\_End\_to\_End\_Data\_Science.ipynb` from this repository.
3. Open [Google Colab](https://colab.research.google.com/) and upload the notebook.
4. Select **Runtime > Run all**.
5. When the upload prompt appears, select `immo\_data.csv`.
6. Allow all cells to finish running.

### Local Python environment

The notebook was independently tested with Python 3.12 and the versions listed in `requirements.txt`. Install these dependencies and use a Jupyter-compatible environment.

```bash
python -m pip install -r requirements.txt
```

Place `immo\_data.csv` in the notebook working directory. Replace the Google Colab upload cell with the following local equivalent:

```python
uploaded = {"immo\_data.csv": None}
```

Run the remaining cells in order, keeping the original model parameters unchanged.

## Generated output files

Running the notebook produces:

* `model\_performance\_comparison.csv`
* `feature\_importance.csv`
* `prediction\_comparison.csv`

## Limitations

* These are advertised rents, not actual rental agreements or present rental prices history.
* After initial data cleaning there are still some implausible extreme observations.
* A single random train-test split is used rather than using a temporal holdout.
* The constant median predictor uses only a constant predictor so all permutation feature importance values are 0.



Future research could also be done on using more robust validation methods, testing valid cleaning techniques, and examining the performance of other algorithms.

