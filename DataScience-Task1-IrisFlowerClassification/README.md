# Iris Flower Classification

Streamlit App Link : https://oibsip-duzhehynuvja4jbizr4chb.streamlit.app/

Data Science Task 1, Oasis Infobyte SIP

## Objective
Predict the species of an Iris flower (setosa, versicolor or virginica) from its sepal and petal measurements.

## Dataset
The Iris dataset loaded from scikit-learn (`load_iris`): 150 samples, 4 numeric features and 3 species, with no missing values.

## Tools
Python, NumPy, pandas, Matplotlib, Seaborn, scikit-learn

## Steps
1. Loaded the data into a pandas DataFrame.
2. Explored it with summary statistics, a pairplot, boxplots and a correlation heatmap.
3. Split the data into 80% training and 20% testing (stratified, `random_state=42`).
4. Trained Logistic Regression, Random Forest and Decision Tree models.
5. Chose the Decision Tree depth (4) using 5-fold grid search.
6. Compared the models using accuracy, precision, recall, F1 score and confusion matrices.

## Results

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Logistic Regression | 0.9667 | 0.9697 | 0.9667 | 0.9666 |
| Decision Tree | 0.9333 | 0.9333 | 0.9333 | 0.9333 |
| Random Forest | 0.9000 | 0.9024 | 0.9000 | 0.8997 |

Logistic Regression performed best, with 1 error in 30 test samples. All three models classified setosa perfectly. The test set is small, so the differences between models may change with another split.

## Screenshots
![Pairplot](1_pairplot.png)
![Correlation heatmap](3_correlation_heatmap.png)
![Logistic Regression confusion matrix](4_logistic_regression_confusion_matrix.png)

## How to run
Streamlit App link : https://oibsip-duzhehynuvja4jbizr4chb.streamlit.app/
