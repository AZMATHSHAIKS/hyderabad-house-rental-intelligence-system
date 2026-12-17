from typing import Literal

from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import numpy as np
import pandas as pd
from sklearn.neighbors import BallTree
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

app = FastAPI(title="Hyderabad House Rental Intelligence System")
from fastapi.middleware.cors import CORSMiddleware

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)
model = joblib.load(BASE_DIR / "models" / "rent_model.pkl")
columns = joblib.load(BASE_DIR / "models" / "model_columns.pkl")

metro = pd.read_csv(BASE_DIR / "datasets" / "metro_stations_clean.csv")
bus = pd.read_csv(BASE_DIR / "datasets" / "bus_stops_clean.csv")

# localities the model saw in training (from its dummy columns)
known_localities = {c.replace("locality_", "") for c in columns if c.startswith("locality_")}

EARTH_KM = 6371
metro_tree = BallTree(np.radians(metro[["lat", "lon"]].values), metric="haversine")
bus_tree = BallTree(np.radians(bus[["lat", "lon"]].values), metric="haversine")


def nearest(tree, table, lat, lon):
    dist, idx = tree.query(np.radians([[lat, lon]]), k=1)
    return table["name"].iloc[idx[0][0]], float(dist[0][0] * EARTH_KM)


class House(BaseModel):
    property_size: int
    type_bhk: Literal["RK1", "BHK1", "BHK2", "BHK3", "BHK4", "BHK4PLUS"]
    bathroom: int
    lat: float
    lon: float
    locality: str
    balconies: float = 1
    floor: int = 1
    totalFloor: int = 4
    property_age: float = 5
    maintenanceAmount: float = 0
    isMaintenance: bool = False
    facing: Literal["N", "S", "E", "W", "NE", "NW", "SE", "SW", "DK", "Unknown"] = "Unknown"
    furnishingDesc: Literal["Full", "Semi", "Unfurnished"] = "Unfurnished"
    parking: Literal["NONE", "TWO_WHEELER", "FOUR_WHEELER", "BOTH"] = "NONE"
    waterSupply: Literal["BOREWELL", "CORPORATION", "CORP_BORE", "Unknown"] = "Unknown"
    gym: bool = False
    lift: bool = False
    swimmingPool: bool = False


@app.get("/")
def home():
    return {"message": "Hyderabad House Rental Intelligence System is running"}


@app.post("/predict")
def predict(house: House):
    metro_name, metro_km = nearest(metro_tree, metro, house.lat, house.lon)
    bus_name, bus_km = nearest(bus_tree, bus, house.lat, house.lon)

    row = house.model_dump()
    row["locality"] = row["locality"].strip().title()   # same cleaning as training
    row["nearest_metro_km"] = metro_km
    row["nearest_bus_km"] = bus_km

    x = pd.DataFrame([row])
    text_cols = ["facing", "furnishingDesc", "locality", "parking", "type_bhk", "waterSupply"]
    x = pd.get_dummies(x, columns=text_cols)
    x = x.reindex(columns=columns, fill_value=0)         # same columns, same order as training

    rent = float(np.expm1(model.predict(x)[0]))          # undo the log

    result = {
        "predicted_rent": int(round(rent, -2)),
        "nearest_metro": {"name": metro_name, "distance_km": round(metro_km, 2)},
        "nearest_bus_stop": {"name": bus_name, "distance_km": round(bus_km, 2)},
    }
    if row["locality"] not in known_localities:
        result["warning"] = "Locality not seen in training; prediction relies mostly on lat/lon."
    return result
