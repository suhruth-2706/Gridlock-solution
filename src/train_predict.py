# src/train_predict.py
import lightgbm as lgb
import numpy as np
import pandas as pd
from utils import calculate_hackerearth_score

def train_and_evaluate(X_train, y_train, X_test):
    """Trains on sequential out-of-time splits with deep hyperparameter structures."""
    
    # Chronological validation split (85% Train / 15% Holdout)
    val_split_idx = int(len(X_train) * 0.85)
    
    X_tr, y_tr = X_train.iloc[:val_split_idx], y_train[:val_split_idx]
    X_val, y_val = X_train.iloc[val_split_idx:], y_train[val_split_idx:]
    
    # Create LightGBM Dataset bindings
    dtrain = lgb.Dataset(X_tr, label=y_tr)
    dval = lgb.Dataset(X_val, label=y_val, reference=dtrain)
    
    # Advanced Hyperparameters tuned for deep high-cardinality spatial learning
    params = {
        'objective': 'regression',
        'metric': 'rmse',
        'boosting_type': 'gbdt',
        'learning_rate': 0.015,        
        'num_leaves': 127,            
        'max_depth': 10,              
        'feature_fraction': 0.7,     
        'bagging_fraction': 0.7,
        'bagging_freq': 1,
        'verbose': -1,
        'random_state': 42,
        'n_jobs': -1
    }
    
    print(">>> Beginning Deep Local Model Validation Training...")
    model = lgb.train(
        params,
        dtrain,
        num_boost_round=3000,
        valid_sets=[dval],
        callbacks=[lgb.early_stopping(stopping_rounds=150, verbose=False)]
    )
    
    # Score local out-of-sample data
    val_preds = model.predict(X_val)
    local_score = calculate_hackerearth_score(y_val, val_preds)
    print(f"\n[SUCCESS] Local Out-of-Time Validation Metric Score: {local_score:.4f}")
    
    # Retrain completely on 100% of historical timelines
    print(">>> Training final model on 100% of the data to capture final day trends...")
    dfull_train = lgb.Dataset(X_train, label=y_train)
    final_model = lgb.train(
        params,
        dfull_train,
        num_boost_round=int(model.best_iteration * 1.15)
    )
    
    # Generate test predictions and cap logical floor
    print(">>> Generating Test Set Predictions...")
    test_preds = final_model.predict(X_test)
    test_preds = np.clip(test_preds, 0, None)
    
    return test_preds