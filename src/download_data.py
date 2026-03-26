import os
import requests
from config import DATA_DIR

URLS = {
    "KDDTrain+.txt": "https://raw.githubusercontent.com/defcom17/NSL_KDD/master/KDDTrain%2B.txt",
    "KDDTest+.txt": "https://raw.githubusercontent.com/defcom17/NSL_KDD/master/KDDTest%2B.txt"
}

def download_data():
    for filename, url in URLS.items():
        filepath = os.path.join(DATA_DIR, filename)
        if not os.path.exists(filepath):
            print(f"Downloading {filename}...")
            response = requests.get(url)
            response.raise_for_status()
            with open(filepath, "w") as f:
                f.write(response.text)
            print(f"Saved {filepath}")
        else:
            print(f"{filename} already exists at {filepath}")

if __name__ == "__main__":
    download_data()
