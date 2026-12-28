import json, pathlib, sys
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
vr = json.loads(pathlib.Path('integration_test_results/validation_results.json').read_text(encoding='utf-8'))
print("WEIGHT CHECK:", json.dumps(vr['weight_check'], indent=2))
print("\nPREPROC CHECK:", json.dumps(vr['preprocessing_check'], indent=2))
print("\nFRESHNESS PIPELINE:", json.dumps(vr['freshness_pipeline'], indent=2))
print("\nFIRST 4 IMAGES:")
for img in vr['per_image'][:4]:
    r = img.get('ripeness', {})
    idx = img['index']
    fname = img['filename']
    cls = img['manifest_class']
    src = img['source']
    orig = img['original_class']
    pred = r.get('predicted_class')
    conf = r.get('confidence')
    probs = r.get('probabilities')
    match = img['checks'].get('prediction_matches_manifest')
    low = r.get('low_confidence')
    warn = r.get('warning')
    print(f"\n[{idx:02}] {fname}")
    print(f"     manifest={cls}  src={src}  orig={orig}")
    print(f"     predicted={pred}  conf={conf}  match={match}  low_conf={low}")
    print(f"     probs={probs}")
    if warn:
        print(f"     warning={warn}")
print("\nSUMMARY:", json.dumps(vr['summary'], indent=2))
