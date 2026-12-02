import pandas as pd
import glob
import os

def inspect_shanghai_t2dm(data_dir: str):
    files = glob.glob(os.path.join(data_dir, "*.xls*"))
    if not files:
        print(f"No files found in {data_dir}")
        return

    sample_file = files[0]
    print(f"Inspecting sample file: {sample_file}")
    
    # Read excel file
    try:
        df = pd.read_excel(sample_file)
        print("\n--- Columns ---")
        print(df.columns.tolist())
        
        print("\n--- Data Types ---")
        print(df.dtypes)
        
        print("\n--- First 5 rows ---")
        print(df.head())
        
        print("\n--- Missing Values ---")
        print(df.isnull().sum())
    except Exception as e:
        print(f"Error reading file: {e}")

if __name__ == "__main__":
    # Adjust this path if running from a different directory
    data_path = os.path.join("..", "data", "raw", "Shanghai_T2DM")
    inspect_shanghai_t2dm(data_path)
