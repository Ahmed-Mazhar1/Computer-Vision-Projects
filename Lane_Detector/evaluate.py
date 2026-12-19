"""Compare results/<clip>_log.csv with data_synthetic/<clip>_truth.csv (bottom-row x of both lines)."""
import csv, sys
import numpy as np
def load(p):
    return [r for r in csv.reader(open(p)) if r and not r[0].startswith("#")][1:]
for clip in sys.argv[1:] or ["day", "dusk", "night"]:
    log, gt = load(f"results/{clip}_log.csv"), load(f"data_synthetic/{clip}_truth.csv")
    el, er, eo, lost, warn_ok, warn_n = [], [], [], 0, 0, 0
    for a, b in zip(log, gt):
        tl, tr, to = float(b[1]), float(b[2]), float(b[3])
        if a[2] == "lost" or a[3] == "lost":
            lost += 1
            continue
        el.append(float(a[4]) - tl); er.append(float(a[5]) - tr)
        if a[8]:
            eo.append(abs(float(a[8]) - to))
    truth_warn = [abs(float(b[3])) > 0.8 for b in gt]
    pred_warn = [a[9] == "1" for a in log]
    tp = sum(t and p for t, p in zip(truth_warn, pred_warn)); fp = sum((not t) and p for t, p in zip(truth_warn, pred_warn))
    print(f"{clip}: frames {len(gt)}, lost {lost}, mean |err| left {np.mean(np.abs(el)):.1f}px right {np.mean(np.abs(er)):.1f}px, "
          f"offset err mean {np.mean(eo):.2f} m max {np.max(eo):.2f} m, warning true {sum(truth_warn)} detected {tp} false {fp}")
