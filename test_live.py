import sys, json, datetime
sys.path.insert(0, '.')
from src.pipeline.inference import ExpiryInferencePipeline

p = ExpiryInferencePipeline(models_dir='models')
today = datetime.date(2026, 10, 4)

tests = [
    ("Fresh Banana just harvested, PERFECT storage 13.5C 90pct RH",
     {"category":"banana","harvest_date":"2026-10-03","storage_temperature":13.5,"humidity":90.0}),
    ("OLD Banana 19 days old, BAD storage 25C 60pct RH",
     {"category":"banana","harvest_date":"2026-09-15","storage_temperature":25.0,"humidity":60.0}),
    ("Fresh Apple, EXCELLENT cold 2C 92pct RH",
     {"category":"apple","harvest_date":"2026-10-01","storage_temperature":2.0,"humidity":92.0}),
    ("Tomato 10 days old, WARM 18C",
     {"category":"tomato","harvest_date":"2026-09-24","storage_temperature":18.0,"humidity":80.0}),
    ("Leafy Greens arrived TODAY perfect cold 1.5C",
     {"category":"leafy_greens","harvest_date":"2026-10-04","storage_temperature":1.5,"humidity":95.0}),
    ("Avocado 15 days old, LOW humidity 55pct RH",
     {"category":"avocado","harvest_date":"2026-09-19","storage_temperature":10.0,"humidity":55.0}),
]

print("="*65)
for label, data in tests:
    r = p.predict(data, current_date=today)
    print(f"TEST: {label}")
    print(f"  Remaining Days : {r['estimated_remaining_days']}")
    print(f"  Expiry Window  : {r['expiry_window']['start']} to {r['expiry_window']['end']}")
    print(f"  Sellable       : {r['sellable']}")
    print(f"  Confidence     : {r['sellability_confidence']}")
    print("-"*65)
