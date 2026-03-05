# Titanic Survival Prediction (Logistic Regression)

This project demonstrates a simple **machine learning pipeline** for predicting passenger survival on the Titanic dataset using **Logistic Regression**. It includes data loading, preprocessing, feature engineering, model training, and evaluation.

The workflow was implemented in a Jupyter/Google Colab notebook.

---

## 📂 Project Overview

The goal of this project is to build a classification model that predicts whether a passenger survived the Titanic disaster based on available passenger features.

The pipeline includes:

1. Loading the Titanic dataset
2. Handling missing values
3. Dropping unnecessary features
4. Encoding categorical variables
5. Splitting the dataset
6. Training a Logistic Regression model
7. Evaluating model performance

---

## 📊 Dataset

The dataset is loaded using **Seaborn's built-in Titanic dataset**.

Features include:

| Feature | Description |
|------|-------------|
| survived | Survival status (0 = No, 1 = Yes) |
| pclass | Passenger class |
| sex | Gender |
| age | Passenger age |
| sibsp | Number of siblings/spouses aboard |
| parch | Number of parents/children aboard |
| fare | Ticket fare |
| embarked | Port of embarkation |
| class | Travel class |
| who | Passenger type |
| adult_male | Whether passenger is an adult male |
| deck | Deck information |
| embark_town | Embarkation town |
| alive | Survival label |
| alone | Whether passenger traveled alone |

---

## ⚙️ Data Preprocessing

Several preprocessing steps were applied.

### Handling Missing Values

Missing **age values** were filled using the **mean age**.

    df["age"] = df["age"].fillna(df["age"].mean())

### Dropping Irrelevant Columns

The following columns were removed from the dataset:

- alive  
- who  
- embarked  
- deck  

    df.drop(["alive", "who", "embarked", "deck"], axis=1, inplace=True)

### Encoding Categorical Variables

Categorical variables were converted into numerical values using **One-Hot Encoding**.

    df = pd.get_dummies(df, drop_first=True)

---

## 🔀 Train-Test Split

The dataset was split into **training and testing sets** using an **80/20 ratio**.

    from sklearn.model_selection import train_test_split

    X = df.drop(columns=["survived"])
    y = df["survived"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

---

## 🤖 Model Training

A **Logistic Regression** model from **scikit-learn** was used.

    from sklearn.linear_model import LogisticRegression

    model = LogisticRegression()
    model.fit(X_train, y_train)

Predictions were generated on the test dataset.

    y_pred = model.predict(X_test)

---

## 📈 Model Evaluation

### Confusion Matrix

    [[91 14]
     [20 54]]

### Classification Report

| Class | Precision | Recall | F1-score |
|------|-----------|--------|---------|
| 0 (Not Survived) | 0.82 | 0.87 | 0.84 |
| 1 (Survived) | 0.79 | 0.73 | 0.76 |

**Overall Accuracy:** `0.81`

---

## 🧰 Technologies Used

- Python  
- Pandas  
- Seaborn  
- Scikit-learn  
- Google Colab / Jupyter Notebook  

---

## 🚀 How to Run

### Clone the Repository

    git clone https://github.com/yourusername/titanic-survival-ml.git

### Install Dependencies

    pip install pandas seaborn scikit-learn

### Run the Notebook

    jupyter notebook titanic.ipynb

---

## 📌 Future Improvements

Possible improvements to this project:

- Apply **feature scaling**
- Try additional models:
  - Random Forest
  - Support Vector Machine (SVM)
  - Gradient Boosting
- Perform **hyperparameter tuning**
- Add **exploratory data analysis (EDA)**
- Deploy the model as a **web application**

---

## 📜 License

This project is open-source and available for **educational purposes**.
