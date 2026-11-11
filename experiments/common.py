import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
RESULTS = os.path.join(ROOT, "results")
WEIGHTS = os.path.join(ROOT, "weights")
os.makedirs(RESULTS, exist_ok=True)
os.makedirs(WEIGHTS, exist_ok=True)


def save_json(name, obj):
    path = os.path.join(RESULTS, name)
    with open(path, "w") as f:
        json.dump(obj, f, indent=1)
    print(f"wrote results/{name}")


def load_json(name):
    with open(os.path.join(RESULTS, name)) as f:
        return json.load(f)


def stamp():
    return time.strftime("%Y-%m-%d %H:%M:%S")
