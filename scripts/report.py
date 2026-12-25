"""Markdown tables for the README, read straight from results/*.json (so no number is typed by hand).

python scripts/report.py > results/report.md
"""
import json
import os

R = "results"


def load(name):
    p = os.path.join(R, name)
    return json.load(open(p)) if os.path.exists(p) else None


def ci(v, c, pct=False, d=3):
    if v is None or c is None:
        return "-"
    if pct:
        return f"{100 * v:.1f}% ({100 * c[0]:.0f}-{100 * c[1]:.0f})"
    return f"{v:.{d}f} ({c[0]:.2f}-{c[1]:.2f})"


def summary_line(m, label):
    return (f"| {label} | {m['n_images']} | {ci(m['map50'], m['map50_ci'])} | {ci(m['cpm'], m['cpm_ci'])} | "
            f"{ci(m['mean_auc'], m['mean_auc_ci'])} |")


def main():
    m = load("test_metrics_by_patient.json") or load("test_metrics.json")
    if m:
        print(f"### Per finding, official test set ({m['n_images']} images; intervals resample {m['resampling']})\n")
        print("| Finding | Test boxes | AP@0.5 | AP@0.3 | Sensitivity at 1 FP/image | FP/image for 80% sensitivity | Image AUC |")
        print("| --- | --- | --- | --- | --- | --- | --- |")
        for name, r in sorted(m["classes"].items(), key=lambda kv: -kv[1]["test_boxes"]):
            fp80 = r["fp_per_image_for_80pct_sens"]
            fp80 = "not reached" if fp80 is None or fp80 != fp80 else f"{fp80:.2f}"
            print(f"| {name} | {r['test_boxes']} | {ci(r['ap50'], r['ap50_ci'])} | {r['ap30']:.3f} | "
                  f"{100 * r['sens_at_1fp']:.1f}% | {fp80} | {ci(r['image_auc'], r['image_auc_ci'])} |")
        print()

    rows = [("All test images", m)]
    for key, label in (("metrics_test_new_patients.json", "Patients not in training"),
                       ("metrics_test_shared_patients.json", "Patients also in training"),
                       ("metrics_test_PA.json", "PA view"), ("metrics_test_AP.json", "AP view")):
        rows.append((label, load(key)))
    if any(r for _, r in rows[1:]):
        print("### By patient and by view (intervals resample patients)\n")
        print("| Test images | n | mAP@0.5 | CPM (FROC) | Mean image AUC |")
        print("| --- | --- | --- | --- | --- |")
        for label, r in rows:
            if r:
                print(summary_line(r, label))
        print()

    new, shared = load("metrics_test_new_patients.json"), load("metrics_test_shared_patients.json")
    if m and new and shared:
        print("### Per finding: test images of new patients against patients also in training (AP@0.5, test boxes)\n")
        print("| Finding | All test images | New patients | Patients also in training |")
        print("| --- | --- | --- | --- |")
        for name, r in sorted(m["classes"].items(), key=lambda kv: -kv[1]["test_boxes"]):
            a, b = new["classes"][name], shared["classes"][name]
            print(f"| {name} | {r['ap50']:.3f} ({r['test_boxes']}) | {a['ap50']:.3f} ({a['test_boxes']}) | "
                  f"{b['ap50']:.3f} ({b['test_boxes']}) |")
        print()

    ps = load("patient_split/test_metrics.json")
    if ps:
        print("### Patient-disjoint split, same detector and training\n")
        print("| Split | Test images | mAP@0.5 | CPM (FROC) | Mean image AUC |")
        print("| --- | --- | --- | --- | --- |")
        if m:
            print(summary_line(m, "Official (shares patients)"))
        print(summary_line(ps, "Patient-disjoint"))
        print()

    pl = load("patients_labels.json")
    if pl:
        p = pl["patients"]
        print(f"Patients: {p['test_images']} test images from {p['test_patients']} patients; "
              f"{p['test_patients_also_in_train']} of these patients also have training images, covering "
              f"{p['test_images_of_patients_also_in_train']} test images. Views: {pl['views']}.\n")
        print("### Report-mined labels (NIH) against radiologists' boxes (ChestX-Det), all images\n")
        print("| Finding | Box and report | Box only | Report only | Kappa | Report finds a boxed finding | Report confirmed by a box |")
        print("| --- | --- | --- | --- | --- | --- | --- |")
        for c, o in pl["labels"]["findings"].items():
            print(f"| {c} | {o['both']} | {o['radiologist_only']} | {o['report_only']} | "
                  f"{ci(o['kappa'], o['kappa_ci'], d=2)} | {ci(o['report_sensitivity'], o['report_sensitivity_ci'], pct=True)} | "
                  f"{ci(o['report_precision'], o['report_precision_ci'], pct=True)} |")
        print()

    for tag, f in (("", "nih_boxes.json"), (" (patient-disjoint model)", "patient_split/nih_boxes.json")):
        nb = load(f)
        if not nb:
            continue
        d = nb["detector"]
        print(f"### NIH's radiologist boxes{tag}: {d['images']} images of patients the detector did not see "
              f"({d['excluded_images_of_training_patients']} left out)\n")
        print("| Finding | NIH boxes | Found (IoU >= 0.3) at the 1 FP/image threshold | Same threshold, ChestX-Det test |")
        print("| --- | --- | --- | --- |")
        for c, o in d["findings"].items():
            print(f"| {c} | {o['nih_boxes']} | {ci(o['sensitivity_nih'], o['sensitivity_nih_ci'], pct=True)} | "
                  f"{100 * o['sensitivity_chestxdet_test']:.1f}% |")
        print()
        if not tag:
            rd = nb["readers"]
            print(f"### Two teams of radiologists on the same {rd['images_with_both']} images\n")
            print("| Finding | NIH boxes | ChestX-Det marks the same finding | Median IoU when it does | IoU >= 0.3 |")
            print("| --- | --- | --- | --- | --- |")
            for c, o in rd["findings"].items():
                mi = "-" if o["median_iou_when_marked"] is None else f"{o['median_iou_when_marked']:.2f}"
                print(f"| {c} | {o['nih_boxes']} | {o['chestxdet_marks_same_finding']} | {mi} | {o['iou_at_least_0.3']} |")
            print()

    for tag, f in (("official split, all test images", "external.json"),
                   ("official split, test images of new patients", "external_new_patients.json"),
                   ("patient-disjoint split", "patient_split/external.json")):
        ex = load(f)
        if not ex:
            continue
        names = list(ex["models"])
        shown = {"padchest": "PadChest", "mimic": "MIMIC-CXR", "chexpert": "CheXpert"}
        print(f"### Classifiers trained at other hospitals, {tag} ({ex['n_images']} test images; image AUC; "
              f"in brackets the detector minus the classifier, 95% interval, resampling "
              f"{ex.get('resampling', 'images')})\n")
        print("| Finding | Test images with it | Detector | " + " | ".join(shown.get(n, n) for n in names) + " |")
        print("| --- | --- | --- | " + " | ".join("---" for _ in names) + " |")
        findings = []
        for n in names:
            for c in ex["models"][n]["classes"]:
                if c not in findings:
                    findings.append(c)
        for c in findings:
            det, cells, k = None, [], None
            for n in names:
                r = ex["models"][n]["classes"].get(c)
                if not r:
                    cells.append("")
                    continue
                k = r["test_images"]
                det = r.get("detector_auc", det)
                cell = f"{r['image_auc']:.3f}"
                if "difference" in r:
                    cell += f" ({r['difference']:+.3f}; {r['difference_ci'][0]:+.2f} to {r['difference_ci'][1]:+.2f})"
                cells.append(cell)
            print(f"| {c} | {k} | {'-' if det is None else f'{det:.3f}'} | " + " | ".join(cells) + " |")
        print()


if __name__ == "__main__":
    main()
