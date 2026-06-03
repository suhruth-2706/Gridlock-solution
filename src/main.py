# src/main.py
import os
import sys
import pandas as pd

# Absolute path enforcement to completely override Windows path parsing loops
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
if CURRENT_DIR not in sys.path:
    sys.path.insert(0, CURRENT_DIR)

from data_pipeline import process_features
from train_predict import train_and_evaluate

def main():
    print("="*60)
    print("  GRIDLOCK 2.0 ADVANCED TRAFFIC PREDICTION PIPELINE  ")
    print("="*60)
    
    # 1. Feature processing Stage
    print("\n[STAGE 1] Running Feature Engineering Pipeline...")
    X_train, y_train, X_test, test_indices = process_features(train_path='data/train.csv', test_path='data/test.csv')
    print(f"-> Train Features Shape: {X_train.shape}")
    print(f"-> Test Features Shape:  {X_test.shape}")
    
    # 2. Deep Training Stage
    print("\n[STAGE 2] Handing Control to Deep Modeling Engine...")
    test_predictions = train_and_evaluate(X_train, y_train, X_test)
    
    # 3. Output Assembly
    print("\n[STAGE 3] Constructing Submission Output...")
    submission_df = pd.DataFrame({
        'Index': test_indices,
        'demand': test_predictions
    })
    
    # Places the output directly in your root project folder
    output_filename = "submission.csv"
    submission_df.to_csv(output_filename, index=False)
    
    print("\n[FINALISED] High-performance 'submission.csv' generated successfully!")
    print(f"-> Row Count: {len(submission_df)} rows")
    print("="*60)

if __name__ == "__main__":
    main()