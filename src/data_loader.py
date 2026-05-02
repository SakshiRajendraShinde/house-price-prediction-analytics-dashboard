import pandas as pd
import numpy as np

def generate_synthetic_data(size=500):
    np.random.seed(42)

    data = pd.DataFrame({
        'area': np.random.randint(500, 5000, size),
        'bedrooms': np.random.randint(1, 5, size),
        'bathrooms': np.random.randint(1, 4, size),
        'age': np.random.randint(0, 30, size),
        'parking': np.random.randint(0, 2, size)
    })

    data['price'] = (
        data['area'] * 3000 +
        data['bedrooms'] * 500000 +
        data['bathrooms'] * 300000 -
        data['age'] * 10000 +
        data['parking'] * 200000 +
        np.random.randint(-100000, 100000, size)
    )

    return data


def load_data():
    return generate_synthetic_data()