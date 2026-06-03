# src/data_pipeline.py
import pandas as pd
import numpy as np

def parse_time_features(df):
    """Parses string timestamps into numerical features and cyclic sin/cos components."""
    df['hour'] = df['timestamp'].apply(lambda x: int(x.split(':')[0]))
    df['minute'] = df['timestamp'].apply(lambda x: int(x.split(':')[1]))
    df['time_in_minutes'] = df['hour'] * 60 + df['minute']
    
    # Cyclic transformations for smooth time continuity
    df['hour_sin'] = np.sin(2 * np.pi * df['time_in_minutes'] / 1440.0)
    df['hour_cos'] = np.cos(2 * np.pi * df['time_in_minutes'] / 1440.0)
    
    # Day features
    df['day_of_week'] = df['day'] % 7
    df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)
    
    # Rush hour flags
    df['is_morning_rush'] = ((df['hour'] >= 7) & (df['hour'] <= 9)).astype(int)
    df['is_evening_rush'] = ((df['hour'] >= 17) & (df['hour'] <= 19)).astype(int)
    return df

def process_features(train_path='data/train.csv', test_path='data/test.csv'):
    """Loads, processes, and structurally prepares the datasets for tree models."""
    train = pd.read_csv(train_path)
    test = pd.read_csv(test_path)
    
    # Identify target column
    target_col = 'demand'
    y_train = train[target_col].values
    
    # Combine sets temporarily for cohesive transformations
    train_len = len(train)
    df = pd.concat([train.drop(columns=[target_col]), test], axis=0).reset_index(drop=True)
    
    # 1. Process Timestamps
    df = parse_time_features(df)
    
    # 2. Advanced Geospatial Traffic Density Feature
    geohash_counts = df['geohash'].value_counts().to_dict()
    df['geohash_density'] = df['geohash'].map(geohash_counts)
    
    # 3. Infrastructure & Category Explicit Mapping
    df['LargeVehicles'] = df['LargeVehicles'].map({'Not Allowed': 0, 'Allowed': 1})
    df['Landmarks'] = df['Landmarks'].map({'No': 0, 'Yes': 1})
    
    # Missing value handling
    df['Temperature'] = df['Temperature'].fillna(df['Temperature'].median())
    df['Weather'] = df['Weather'].fillna('Unknown')
    df['RoadType'] = df['RoadType'].fillna('Unknown')
    
    # Convert high-cardinality strings to structured categorical codes
    categorical_cols = ['geohash', 'RoadType', 'Weather']
    for col in categorical_cols:
        df[col] = df[col].astype('category')
        
    # Re-split back into structured train and test spaces
    X_train = df.iloc[:train_len].copy()
    X_test = df.iloc[train_len:].copy()
    
    # Drop operational non-feature indices
    drop_cols = ['Index', 'timestamp']
    X_train = X_train.drop(columns=drop_cols)
    X_test = X_test.drop(columns=drop_cols)
    
    return X_train, y_train, X_test, test['Index'].values