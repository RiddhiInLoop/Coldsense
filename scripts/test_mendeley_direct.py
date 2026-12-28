import urllib.request
import json

test_urls = [
    "https://data.mendeley.com/datasets/h6n5srjjyw/1/files",
    "https://data.mendeley.com/public-files/datasets/h6n5srjjyw/files",
    "https://data.mendeley.com/datasets/h6n5srjjyw/1/download",
    "https://data.mendeley.com/datasets/h6n5srjjyw/download",
    "https://prod-dcd-datasets-cache-zipfiles.s3.eu-west-1.amazonaws.com/h6n5srjjyw-1.zip",
    "https://prod-dcd-datasets-cache-zipfiles.s3.eu-west-1.amazonaws.com/ptfscwtnyz-2.zip",
    "https://prod-dcd-datasets-cache-zipfiles.s3.eu-west-1.amazonaws.com/d5tczj7fs7-2.zip",
]

for url in test_urls:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"}, method="HEAD")
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            print(f"[OK {resp.status}] {url} | Content-Length: {resp.headers.get('Content-Length')} | Type: {resp.headers.get('Content-Type')}")
    except urllib.error.HTTPError as e:
        print(f"[{e.code}] {url}")
    except Exception as e:
        print(f"[ERR] {url} -> {e}")
