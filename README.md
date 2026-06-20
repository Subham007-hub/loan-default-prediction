
# Loan Default Prediction

A machine learning project for predicting loan approval status based on applicant details.

The model is trained using Random Forest Classifier and the application interface is built using Streamlit.


## About the Project

This project uses loan application data to predict whether a loan will be approved or not.

The workflow includes:
- Data cleaning
- Exploratory data analysis
- Feature processing
- Model training
- Prediction using saved model


## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-Learn
- Matplotlib
- Seaborn
- Streamlit


## Project Files

```
project1/

├── data/
│   ├── train.csv
│   └── test.csv
│
├── app.py
├── loan.ipynb
├── loan_prediction_model.pkl
├── feature_cols.pkl
├── README.md
│
├── correlation_heatmap.png
├── eda_charts.png
├── feature_importance.png
└── model_comparison.png
```


## Model

Random Forest Classifier is used for prediction.

The trained model is saved as:

```
loan_prediction_model.pkl
```

and loaded in the Streamlit app for making predictions.


## Running the Project

Install the required packages:

```bash
pip install pandas numpy scikit-learn streamlit matplotlib seaborn
```

Start the application:

```bash
streamlit run app.py
```


## Output

The application takes loan applicant information as input and predicts the loan approval result.


## Author

Subham
