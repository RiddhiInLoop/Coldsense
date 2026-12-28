"""Select validation images from the experiment manifest."""
import csv, pathlib, json, random, os, sys

sys.stdout.reconfigure(encoding='utf-8', errors='replace')

mpath = pathlib.Path('experiments/ripeness_preserving_experiment/data_manifest_v2.csv')
rows = []
with open(mpath, newline='', encoding='utf-8') as f:
    reader = csv.DictReader(f)
    for row in reader:
        rows.append(row)

by_class_source = {}
for r in rows:
    if r.get('status') != 'included' or r.get('split') != 'test':
        continue
    cls = r['normalized_class']
    src = r.get('source', 'unknown')
    fp  = pathlib.Path(r['file_path'])
    key = (cls, src)
    if key not in by_class_source:
        by_class_source[key] = []
    if fp.exists():
        by_class_source[key].append(r)

print('Test images on disk by (class, source):')
for (cls, src), recs in sorted(by_class_source.items()):
    print(f'  ({cls}, {src}): {len(recs)} images')
print()

random.seed(42)
selected = []
for cls in ['overripe', 'ripe', 'semi_ripe', 'unripe']:
    for src in ['bananaid_original', 'bananaimagebd_original']:
        recs = by_class_source.get((cls, src), [])
        picks = random.sample(recs, min(2, len(recs)))
        for p in picks:
            selected.append({
                'manifest_class': cls,
                'source': src,
                'path': p['file_path'],
                'original_class': p['original_class'],
                'filename': p['filename'],
            })

print(f'Selected {len(selected)} validation images:')
for s in selected:
    label = s["manifest_class"]
    src   = s["source"]
    fname = pathlib.Path(s["path"]).name
    print(f'  [{label}] ({src}) {fname}')

out = pathlib.Path('integration_test_results')
out.mkdir(exist_ok=True)
with open(out / 'selected_images.json', 'w', encoding='utf-8') as f:
    json.dump(selected, f, indent=2)
print(f'\nSaved {len(selected)} entries to integration_test_results/selected_images.json')
