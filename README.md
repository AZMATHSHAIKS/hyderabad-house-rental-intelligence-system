# Hyderabad House Rental Intelligence System

## Project Overview
The Hyderabad House Rental Intelligence System is a Machine Learning-based backend application designed to predict house rental prices in Hyderabad.

It uses property characteristics and geographical information to estimate rental prices and analyse nearby public transport connectivity.

## Key Features
- House rental price prediction.
- Nearest Hyderabad Metro Station identification.
- Nearest bus stop identification.
- Distance calculation using BallTree.
- REST API development using FastAPI.
- Machine Learning model integration.

## Technologies Used
- Python
- Pandas
- NumPy
- Scikit-learn
- FastAPI
- Uvicorn
- Joblib

## Project Structure

```text
hyderabad-house-rental-intelligence-system/
│
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
│──house_rent_data_cleaning_and_ml.ipynb
├── datasets/
│   ├── metro_stations_clean.csv
│   └── bus_stops_clean.csv
│
└── models/
    ├── rent_model.pkl
    └── model_columns.pkl
```

## Installation

1. Clone the repository.

2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Start the FastAPI server:

```bash
python -m uvicorn app:app --reload
```

4. Open API documentation:

```text
http://127.0.0.1:8000/docs
```

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | / | Check API status |
| POST | /predict | Predict house rental price |

## Author
Shaik Azmath
