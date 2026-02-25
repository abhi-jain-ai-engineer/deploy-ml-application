import pandas as pd
import os
import yaml

def load_params():
    with open("params.yaml") as f:
        return yaml.safe_load(f)

def ingest_data():
    params = load_params()
    url = params["data"]["source_url"]
    out_path = params["data"]["raw_path"]
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    print(f"Downloading data from: {url}")
    df = pd.read_csv(url)
    df.to_csv(out_path, index=False)
    print(f"Data saved: {out_path} ({len(df)} rows)")
    return df

if __name__ == "__main__":
    ingest_data()
