# Gold Price Prediction Using Machine Learning

## Project Overview

This project uses Machine Learning to predict gold prices based on historical financial market data and related economic indicators.

A **Random Forest Regression** model is developed to identify relationships between gold prices and other financial variables, including the S&P 500 Index (SPX), Crude Oil ETF (USO), Silver Price (SLV), and EUR/USD exchange rate.

The project covers the complete machine learning workflow, from data exploration and preprocessing to model training, evaluation, and saving the trained model for future predictions.

## Objectives

- Analyze historical gold price data and related financial indicators.
- Explore correlations between gold prices and other market variables.
- Identify important features influencing gold prices.
- Develop a predictive model using Random Forest Regression.
- Evaluate model performance using the R² score.
- Save and reuse the trained model for making predictions on new data.

## Dataset Description

The dataset contains historical financial market observations with the following columns:

| Feature | Description |
|---|---|
| Date | Historical observation date |
| SPX | S&P 500 Stock Market Index |
| GLD | Gold ETF price (prediction target) |
| USO | United States Oil Fund price |
| SLV | Silver ETF price |
| EUR/USD | Euro to US Dollar exchange rate |

**Dataset Statistics:**
- Total Records: 2,290
- Total Columns: 6
- Historical Period: 2008–2018
- Missing Values: None

The target variable is `GLD`, while `SPX`, `USO`, `SLV`, and `EUR/USD` are used as independent variables.

## Technologies & Libraries

The project was developed using Python and the following libraries:

- **Python** – Programming language
- **NumPy** – Numerical computations
- **Pandas** – Data manipulation and analysis
- **Matplotlib** – Data visualization
- **Seaborn** – Statistical visualization
- **Scikit-learn** – Machine learning and model evaluation
- **Joblib** – Model serialization and loading
- **Jupyter Notebook** – Development environment

## Project Workflow

### 1. Data Loading and Exploration

- Imported the dataset using Pandas.
- Examined dataset dimensions, column types, and statistical summaries.
- Checked for missing values and data quality.
- Converted the `Date` column into a datetime format.

### 2. Exploratory Data Analysis (EDA)

Performed exploratory analysis to understand the relationships between financial indicators and gold prices.

Key activities included:

- Statistical analysis using descriptive statistics.
- Correlation analysis between numerical variables.
- Correlation heatmap visualization.
- Distribution analysis of gold prices.
- Visual exploration of financial market indicators.

### 3. Feature Selection

Separated the independent variables and target variable.

**Independent Features:**
- SPX
- USO
- SLV
- EUR/USD

**Target Variable:**
- GLD

The Date column was excluded from model training.

### 4. Train-Test Split

Divided the dataset into training and testing subsets using Scikit-learn.

- Training Data: 80%
- Testing Data: 20%
- Random State: 10

### 5. Model Development

Implemented a Random Forest Regressor with 100 decision trees.

Random Forest is an ensemble learning algorithm that combines predictions from multiple decision trees to produce a final regression prediction.

The model was trained using the selected financial indicators to estimate gold prices.

### 6. Model Evaluation

Evaluated the trained model using the R² (coefficient of determination) score.

**Model Performance:**

| Evaluation Metric | Result |
|---|---:|
| R² Score | 0.98946 |
| R² Percentage | 98.95% |

The model achieved an R² score of approximately 0.9895 on the test dataset, indicating that it explains a substantial proportion of the variation in the test-set gold prices.

### 7. Model Persistence and Prediction

Used Joblib to save the trained Random Forest model as `model.joblib`.

The saved model can be loaded later to generate predictions without retraining.

The notebook also demonstrates interactive prediction by accepting four financial indicator values:

- SPX
- USO
- SLV
- EUR/USD

The model then generates an estimated GLD price.

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/Anjan580/Gold-Price-Prediction-using-Machine-Learning.git
```

### 2. Navigate to the Project Directory

```bash
cd Gold-Price-Prediction-using-Machine-Learning
```

### 3. Install Dependencies

```bash
pip install numpy pandas matplotlib seaborn scikit-learn joblib jupyter
```

### 4. Run the Jupyter Notebook

```bash
jupyter notebook
```

Open `Gold-Price-Prediction.ipynb` and execute the notebook cells sequentially.

Make sure `gld_price_data.csv` is available in the project directory.

## Project Structure

```text
Gold-Price-Prediction-using-Machine-Learning/
│
├── Gold-Price-Prediction.ipynb
├── gld_price_data.csv
├── model.joblib
└── README.md
```

*Note: `model.joblib` is generated when the notebook's model-saving cell is executed.*

## Key Learnings

Through this project, I gained practical experience in:

- Exploratory Data Analysis and statistical analysis.
- Understanding correlations between financial variables.
- Data preprocessing and feature selection.
- Supervised Machine Learning.
- Random Forest Regression.
- Model evaluation using R² score.
- Saving and loading trained machine learning models using Joblib.
- Generating predictions using new input data.

## Limitations and Future Improvements

Although the model achieved a strong R² score, there are several opportunities to improve the project:

- Experiment with other regression algorithms such as Linear Regression, Decision Tree, XGBoost, and Gradient Boosting.
- Perform hyperparameter tuning using GridSearchCV or RandomizedSearchCV.
- Evaluate the model using MAE, MSE, RMSE, and other regression metrics.
- Use chronological train-test splitting to better simulate real-world financial forecasting.
- Incorporate additional economic indicators and recent financial market data.
- Develop an interactive web application using Streamlit or FastAPI.

## Disclaimer

This project is intended for educational and research purposes only. The predictions generated by the model should not be considered financial or investment advice.

## Author

**Anjan Kumar Pokhrel**

Data Analyst | Machine Learning Enthusiast

- GitHub: [Anjan580](https://github.com/Anjan580)
- LinkedIn: [Anjan Pokhrel](https://www.linkedin.com/in/anjan-pokhrel/)

---

If you find this project useful, consider giving the repository a ⭐ on GitHub.
