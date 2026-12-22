# Predictive Analytics Using Historical Data

## Project Overview
This project uses historical sales data to analyze past performance and predict future sales trends using Python and Machine Learning.

It provides an interactive dashboard built with Streamlit.

## Objectives
- Analyze historical sales data.
- Visualize sales trends.
- Predict future sales.
- Evaluate model performance.
- Download forecast results as a CSV file.

## Technologies Used
- Python
- Streamlit
- Pandas
- NumPy
- Matplotlib
- Linear Regression

## Features
1. Upload historical sales CSV data.
2. View historical sales records.
3. Calculate total and average sales.
4. Visualize historical sales trends.
5. Train a Linear Regression model.
6. Evaluate prediction performance using MAE, RMSE and R².
7. Compare actual and predicted sales.
8. Forecast future sales for 1–12 months.
9. Download forecast results as CSV.

## Project Structure

```text
Predictive Analytics Using Historical Data/
│
├── app.py
├── historical_data.csv
├── requirements.txt
└── README.md
```

## Installation

Install the required libraries:

```bash
pip install -r requirements.txt
```

## Run the Application

```bash
python -m streamlit run app.py
```

## Dataset
The project includes a sample historical sales dataset with Date and Sales columns.

Users can also upload their own CSV files.

## Machine Learning Model
Linear Regression is used to analyze historical sales patterns and estimate future sales.

The predictions are estimates and may not reflect actual future sales.

## Expected Outcome
An interactive dashboard that helps users understand historical sales performance and explore estimated future sales trends.

## Author
C Muni Drakshayani

## Conclusion
This project demonstrates how Python, data visualization and Linear Regression can be used to build a simple predictive analytics application.