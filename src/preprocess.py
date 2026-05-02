def preprocess_data(df):
    # No missing values in synthetic data
    # In real case: handle nulls, encoding, scaling

    X = df.drop('price', axis=1)
    y = df['price']

    return X, y