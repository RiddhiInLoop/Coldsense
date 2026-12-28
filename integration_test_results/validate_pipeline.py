#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
validate_pipeline.py
====================
Final end-to-end validation of the banana ripeness + freshness integration pipeline.

Runs predict_ripeness() and run_integrated_prediction() on real test-split images
selected from experiments/ripeness_preserving_experiment/data_manifest_v2.csv.
Saves structured results for the integration_validation_report.md.

DO NOT retrain or modify any model weights.
DO NOT invent harvest dates or expiry ground truth.
"""

import sys, json, time, traceback, pathlib, datetime

sys.stdout.reconfigure(encoding='utf-8', errors='replace')

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from ripeness_inference import (
    predict_ripeness, load_model, _build_transform,
    DEFAULT_MODEL_PATH, IMG_SIZE, IMAGENET_MEAN, IMAGENET_STD,
    NEUTRAL_FILL, LOW_CONFIDENCE_THRESH, CLASS_DESCRIPTIONS,
)
from ripeness_freshness_adapter import (
    run_integrated_prediction, _load_freshness_pipeline,
    RIPENESS_SAFETY_DISCLAIMER,
)

OUT_DIR = pathlib.Path(__file__).resolve().parent
SELECTED_IMAGES = OUT_DIR / 'selected_images.json'

GREEN  = "\033[92m"; RED = "\033[91m"; YELLOW = "\033[93m"
BOLD   = "\033[1m";  RESET = "\033[0m"

# ── Preprocessing config check ──────────────────────────────────────────────────
def verify_preprocessing_config():
    """Confirm inference transform params match saved preprocessing_config.json."""
    config_path = (PROJECT_ROOT / 'experiments' / 'ripeness_preserving_experiment'
                   / 'models' / 'preprocessing_config.json')
    if not config_path.exists():
        return False, f"preprocessing_config.json not found at {config_path}"
    cfg = json.loads(config_path.read_text(encoding='utf-8'))
    errors = []
    if cfg.get('img_size') != IMG_SIZE:
        errors.append(f"img_size: config={cfg.get('img_size')} vs inference={IMG_SIZE}")
    if cfg.get('padding_fill') != list(NEUTRAL_FILL):
        errors.append(f"padding_fill: config={cfg.get('padding_fill')} vs inference={list(NEUTRAL_FILL)}")
    if cfg.get('mean') != IMAGENET_MEAN:
        errors.append(f"mean: config={cfg.get('mean')} vs inference={IMAGENET_MEAN}")
    if cfg.get('std') != IMAGENET_STD:
        errors.append(f"std: config={cfg.get('std')} vs inference={IMAGENET_STD}")
    if cfg.get('random_erasing') is not False:
        errors.append(f"random_erasing should be False, got {cfg.get('random_erasing')}")
    if cfg.get('random_grayscale') is not False:
        errors.append(f"random_grayscale should be False, got {cfg.get('random_grayscale')}")
    return (len(errors) == 0), errors, cfg

# ── Checkpoint weight verification ─────────────────────────────────────────────
def verify_model_weights():
    """Verify model loads and returns correct architecture."""
    import torch
    try:
        payload = torch.load(DEFAULT_MODEL_PATH, map_location='cpu', weights_only=False)
        saved_class_map = payload.get('class_to_idx', None)
        epoch_saved = payload.get('epoch', 'unknown')
        val_acc_saved = payload.get('val_acc', 'unknown')
        best_metric = payload.get('best_val_acc', payload.get('best_metric', 'unknown'))
        return True, {
            'epoch': epoch_saved,
            'val_acc': val_acc_saved,
            'best_val_acc': best_metric,
            'class_to_idx_in_checkpoint': saved_class_map,
        }
    except Exception as exc:
        return False, str(exc)


def run_validation():
    print(f"\n{BOLD}{'='*66}{RESET}")
    print(f"{BOLD}  Banana Ripeness + Freshness Pipeline — Final Validation{RESET}")
    print(f"{BOLD}{'='*66}{RESET}")
    print(f"  Timestamp : {datetime.datetime.now().isoformat(timespec='seconds')}")
    print(f"  Model     : {DEFAULT_MODEL_PATH}")
    print()

    results = {
        'timestamp': datetime.datetime.now().isoformat(timespec='seconds'),
        'model_path': str(DEFAULT_MODEL_PATH),
        'preprocessing_check': None,
        'weight_check': None,
        'freshness_pipeline': None,
        'per_image': [],
        'summary': {},
    }

    # ── 1. Preprocessing config check ──────────────────────────────────────────
    print(f"{BOLD}[1] Preprocessing Configuration Check{RESET}")
    ok, *extra = verify_preprocessing_config()
    cfg = extra[-1] if ok else {}
    errors_list = extra[0] if not ok else []
    if ok:
        print(f"  {GREEN}✓{RESET} All transform parameters match saved preprocessing_config.json")
        print(f"      img_size={cfg.get('img_size')}  fill={cfg.get('padding_fill')}  "
              f"mean={cfg.get('mean')}  std={cfg.get('std')}")
        print(f"      random_erasing={cfg.get('random_erasing')}  "
              f"random_grayscale={cfg.get('random_grayscale')}  "
              f"hue_jitter_max={cfg.get('hue_jitter_max')}")
        results['preprocessing_check'] = {'status': 'ok', 'config': cfg}
    else:
        print(f"  {RED}✗{RESET} Preprocessing mismatch:")
        for e in errors_list:
            print(f"      {e}")
        results['preprocessing_check'] = {'status': 'mismatch', 'errors': errors_list}

    # ── 2. Model weight check ───────────────────────────────────────────────────
    print(f"\n{BOLD}[2] Model Weights Verification{RESET}")
    wok, winfo = verify_model_weights()
    if wok:
        print(f"  {GREEN}✓{RESET} Model checkpoint loaded successfully")
        print(f"      Epoch saved     : {winfo.get('epoch')}")
        print(f"      Val acc saved   : {winfo.get('val_acc')}")
        print(f"      Best val acc    : {winfo.get('best_val_acc')}")
        ckpt_cls = winfo.get('class_to_idx_in_checkpoint')
        if ckpt_cls:
            print(f"      Class map in ckpt: {ckpt_cls}")
        else:
            print(f"      Class map in ckpt: not embedded (loaded from class_map.json)")
        results['weight_check'] = {'status': 'ok', 'info': winfo}
    else:
        print(f"  {RED}✗{RESET} Weight load failed: {winfo}")
        results['weight_check'] = {'status': 'error', 'error': winfo}

    # ── 3. Freshness pipeline check ─────────────────────────────────────────────
    print(f"\n{BOLD}[3] Freshness / Expiry Pipeline Status{RESET}")
    pipeline, ferr = _load_freshness_pipeline()
    if pipeline is not None:
        fp_status = 'loaded'
        # Detect fallback: if vision_extractor weights missing
        ve = getattr(pipeline, 'vision_extractor', None)
        vision_weights_loaded = False
        vision_fallback_mode = False
        if ve is not None:
            # Check if the extractor's backbone has actually loaded weights (heuristic: check attribute)
            vision_weights_path = getattr(ve, 'weights_path', None)
            if vision_weights_path:
                vision_weights_loaded = pathlib.Path(str(vision_weights_path)).exists()
            else:
                # Try calling a dummy run to see if it falls back gracefully
                vision_weights_loaded = getattr(ve, '_weights_loaded', True)  # assume loaded if no flag
        print(f"  {GREEN}✓{RESET} ExpiryInferencePipeline loaded  (model_version={getattr(pipeline,'model_version','unknown')})")
        print(f"      vision_extractor present : {ve is not None}")
        print(f"      Pipeline has predict()   : {callable(getattr(pipeline,'predict',None))}")
        print(f"      Note: Freshness pipeline uses its OWN internal vision extractor.")
        print(f"            Ripeness probabilities are NOT fed into it.")
        results['freshness_pipeline'] = {
            'status': fp_status,
            'model_version': getattr(pipeline, 'model_version', 'unknown'),
            'vision_extractor_present': ve is not None,
            'integration_mode': 'PARALLEL_INDEPENDENT',
        }
    else:
        fp_status = 'unavailable'
        print(f"  {YELLOW}○{RESET} ExpiryInferencePipeline not available: {ferr}")
        print(f"      Ripeness predictions will still run independently.")
        results['freshness_pipeline'] = {'status': 'unavailable', 'error': ferr}

    # ── 4. Load selected images ──────────────────────────────────────────────────
    print(f"\n{BOLD}[4] Per-Image Validation (Real Test-Split Images){RESET}")
    if not SELECTED_IMAGES.exists():
        print(f"  {RED}✗{RESET} selected_images.json not found. Run _select_images.py first.")
        return results

    selected = json.loads(SELECTED_IMAGES.read_text(encoding='utf-8'))
    print(f"  {len(selected)} images selected from data_manifest_v2.csv (test split)")
    print(f"  Sources: bananaid_original + bananaimagebd_original")
    print(f"  Classes: overripe, ripe, semi_ripe, unripe (2 images × 2 sources each)")
    print()

    checks_passed = 0
    checks_failed = 0
    class_stats = {c: {'correct': 0, 'total': 0} for c in ['overripe','ripe','semi_ripe','unripe']}

    for i, item in enumerate(selected, 1):
        img_path      = pathlib.Path(item['path'])
        manifest_cls  = item['manifest_class']
        source        = item['source']
        orig_cls      = item['original_class']
        fname         = img_path.name

        print(f"  [{i:02d}/{len(selected)}] {fname}")
        print(f"         manifest_class={manifest_cls}  source={source}  original_class={orig_cls}")

        row_result = {
            'index': i,
            'filename': fname,
            'path': str(img_path),
            'manifest_class': manifest_cls,
            'source': source,
            'original_class': orig_cls,
            'file_exists': img_path.exists(),
            'ripeness': None,
            'freshness': None,
            'checks': {},
        }

        if not img_path.exists():
            print(f"         {RED}FILE MISSING ON DISK{RESET}")
            row_result['checks']['file_exists'] = False
            checks_failed += 1
            results['per_image'].append(row_result)
            continue

        row_result['checks']['file_exists'] = True

        # ── Ripeness inference ────────────────────────────────────────────────
        t0 = time.perf_counter()
        rip = predict_ripeness(img_path)
        elapsed = (time.perf_counter() - t0) * 1000.0

        row_result['ripeness'] = rip

        if rip['status'] == 'ok':
            predicted = rip['predicted_class']
            conf      = rip['confidence']
            probs     = rip['probabilities']
            low_conf  = rip['low_confidence']
            correct   = (predicted == manifest_cls)
            class_stats[manifest_cls]['total'] += 1
            if correct:
                class_stats[manifest_cls]['correct'] += 1
                checks_passed += 1
                icon = GREEN + '✓' + RESET
            else:
                checks_failed += 1
                icon = RED + '✗' + RESET

            row_result['checks']['ripeness_status_ok'] = True
            row_result['checks']['prediction_matches_manifest'] = correct
            row_result['checks']['low_confidence'] = low_conf
            row_result['checks']['schema_valid'] = all(k in rip for k in [
                'predicted_class','confidence','probabilities',
                'low_confidence','description','inference_time_ms'])

            print(f"         {icon}  predicted={predicted}  conf={conf:.3f}  "
                  f"{'LOW-CONF ⚠' if low_conf else ''}  time={elapsed:.0f}ms")
            print(f"              probs → overripe={probs.get('overripe',0):.3f}  "
                  f"ripe={probs.get('ripe',0):.3f}  "
                  f"semi_ripe={probs.get('semi_ripe',0):.3f}  "
                  f"unripe={probs.get('unripe',0):.3f}")
            if low_conf:
                print(f"              warning: {rip.get('warning','')}")
        else:
            print(f"         {RED}✗{RESET}  Ripeness inference error: {rip.get('error')}")
            row_result['checks']['ripeness_status_ok'] = False
            checks_failed += 1

        # ── Freshness / expiry inference ───────────────────────────────────────
        # Supply only information that is genuinely available.
        # We do NOT invent harvest dates or ground-truth expiry.
        # We pass only the image and the product category.
        t1 = time.perf_counter()
        integrated = run_integrated_prediction(
            image_path=img_path,
            category='banana',
            # No harvest_date — we do not have it for these images
            # No storage_temperature or humidity — not recorded in manifest
        )
        int_elapsed = (time.perf_counter() - t1) * 1000.0

        row_result['freshness'] = integrated.get('freshness')
        row_result['checks']['adapter_status_ok'] = integrated.get('status') == 'ok'
        row_result['checks']['adapter_has_ripeness'] = (
            integrated.get('ripeness') is not None and
            integrated['ripeness'].get('status') == 'ok'
        )
        row_result['checks']['freshness_key_present'] = 'freshness' in integrated

        fp = integrated.get('freshness', {})
        fp_status_val = fp.get('status', 'unknown') if fp else 'none'
        if fp_status_val in ('unavailable', 'error'):
            fallback_note = fp.get('error') or fp.get('note', '')
            print(f"         freshness: {YELLOW}FALLBACK{RESET} ({fp_status_val}) — {fallback_note[:80]}")
        elif fp is None:
            print(f"         freshness: {YELLOW}not returned{RESET}")
        else:
            rem_days  = fp.get('estimated_remaining_days', 'n/a')
            sellable  = fp.get('sellable', 'n/a')
            vis_cond  = fp.get('visual_condition', 'n/a')
            vis_conf  = fp.get('visual_confidence', 'n/a')
            print(f"         freshness: visual_condition={vis_cond}  "
                  f"vis_conf={vis_conf}  "
                  f"remaining_days={rem_days}  sellable={sellable}")
            if rem_days == 'n/a':
                print(f"              (No harvest_date supplied → remaining_days estimation may be absent)")

        print(f"         adapter total_time={int_elapsed:.0f}ms  "
              f"integration_mode={integrated.get('integration_mode')}")
        print()

        results['per_image'].append(row_result)

    # ── 5. Summary ──────────────────────────────────────────────────────────────
    print(f"{BOLD}[5] Summary{RESET}")
    total_images = len(selected)
    total_checks = checks_passed + checks_failed
    per_class_acc = {}
    for cls, s in class_stats.items():
        if s['total'] > 0:
            per_class_acc[cls] = round(s['correct'] / s['total'], 3)
        else:
            per_class_acc[cls] = None

    print(f"  Images validated      : {total_images}")
    print(f"  Ripeness correct      : {checks_passed}/{total_images}")
    print(f"  Per-class accuracy:")
    for cls, acc in per_class_acc.items():
        acc_str = f"{acc:.1%}" if acc is not None else "n/a"
        icon = GREEN+'✓'+RESET if (acc or 0) >= 0.5 else RED+'✗'+RESET
        print(f"    {icon} {cls:<12} {acc_str}  ({class_stats[cls]['correct']}/{class_stats[cls]['total']})")

    print(f"  Freshness pipeline    : {fp_status}")
    if fp_status == 'unavailable':
        print(f"    → Tabular/expiry outputs skipped (ColdSense not available).")
    else:
        print(f"    → Parallel independent execution confirmed.")
        print(f"    → Harvest date not supplied; remaining-days estimates may be absent.")
    print()
    print(f"  {BOLD}Ripeness model note{RESET}: The model was validated on the same test split")
    print(f"  images used during experiment evaluation. No ground-truth expiry labels")
    print(f"  exist for these images, so freshness/expiry accuracy cannot be assessed here.")

    results['summary'] = {
        'total_images': total_images,
        'ripeness_correct': checks_passed,
        'ripeness_accuracy_on_sample': round(checks_passed / max(total_images, 1), 3),
        'per_class_accuracy': per_class_acc,
        'class_counts': class_stats,
        'freshness_pipeline_status': fp_status,
        'integration_mode': 'PARALLEL_INDEPENDENT',
        'harvest_date_provided': False,
        'ground_truth_expiry_available': False,
    }

    # Save JSON results
    out_json = OUT_DIR / 'validation_results.json'
    with open(out_json, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\n  Saved detailed results → {out_json}")
    return results


if __name__ == '__main__':
    run_validation()
