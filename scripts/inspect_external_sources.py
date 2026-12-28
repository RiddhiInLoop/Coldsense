import json
import urllib.request
import urllib.error

urls = [
    ("BananaID", "https://data.mendeley.com/api/datasets/h6n5srjjyw/1"),
    ("BananaImageBD", "https://data.mendeley.com/api/datasets/ptfscwtnyz/2"),
    ("Longitudinal", "https://data.mendeley.com/api/datasets/d5tczj7fs7/2"),
    ("Roboflow", "https://universe.roboflow.com/roboflow-universe-projects/banana-ripeness-classification/dataset/1"),
]

for name, u in urls:
    print(f"\n--- Checking {name} ({u}) ---")
    req = urllib.request.Request(u, headers={"User-Agent": "Mozilla/5.0"})
    try:
        with urllib.request.urlopen(req, timeout=12) as resp:
            content_type = resp.headers.get("Content-Type", "")
            raw = resp.read()
            if "application/json" in content_type:
                data = json.loads(raw.decode("utf-8"))
                print(f"Title: {data.get('name') or data.get('title')}")
                files = data.get("files", [])
                print(f"File count: {len(files)}")
                for f in files[:5]:
                    print(f"  - {f.get('name')} | {f.get('size')} bytes | {f.get('download_url')}")
            else:
                print(f"Status: {resp.status}, Content-Type: {content_type}, Size: {len(raw)} bytes")
    except Exception as e:
        print(f"Error checking {name}: {e}")
