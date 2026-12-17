"""Train (fine-tune) a YOLO PPE detector and install it as models/ppe_best.pt.

Default dataset is Ultralytics' Construction-PPE dataset (helmet, vest, gloves,
boots, goggles, person and their "no_*" counterparts). It downloads
automatically on first use. Any YOLO-format dataset YAML works too - class
names are normalised by ppe_guard.classes, so "Hardhat"/"NO-Hardhat"/"Safety
Vest" style labels are fine.

Examples
    python scripts/train.py                                   # GPU recommended
    python scripts/train.py --model yolo11s.pt --epochs 150 --batch 32
    python scripts/train.py --data path/to/data.yaml --export onnx
    python scripts/train.py --epochs 1 --fraction 0.05        # quick smoke test
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def resolve_data(data: str) -> str:
    """Make a dataset YAML's relative `path:` relative to the YAML file itself (Ultralytics would
    otherwise resolve it against its global datasets dir), so a dataset kept inside the project works
    wherever the project is moved."""
    import yaml

    p = Path(data)
    if not p.is_file():
        return data  # built-in name like construction-ppe.yaml
    cfg = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    ds = cfg.get("path")
    if ds and not Path(ds).is_absolute() and (p.parent / ds).exists():
        cfg["path"] = str((p.parent / ds).resolve())
        out = ROOT / "runs" / f"_resolved_{p.name}"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
        return str(out)
    return data


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default="construction-ppe.yaml", help="Dataset YAML (default: Ultralytics Construction-PPE)")
    p.add_argument("--model", default="yolo11n.pt", help="Base checkpoint: yolo11n/s/m.pt")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=16, help="-1 = auto batch for GPU memory")
    p.add_argument("--device", default=None, help="0, 0,1, cpu ... (default: auto)")
    p.add_argument("--patience", type=int, default=25, help="Early-stopping patience")
    p.add_argument("--fraction", type=float, default=1.0, help="Fraction of training set to use")
    p.add_argument("--name", default="ppe")
    p.add_argument("--export", choices=["onnx", "openvino", "engine"], help="Also export for faster CPU/GPU inference")
    p.add_argument("--out", default=str(ROOT / "models" / "ppe_best.pt"))
    a = p.parse_args()

    from ultralytics import YOLO

    from ppe_guard.classes import model_capabilities

    a.data = resolve_data(a.data)
    model = YOLO(a.model)
    model.train(
        data=a.data, epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, device=a.device, patience=a.patience,
        fraction=a.fraction, project=str(ROOT / "runs"), name=a.name, exist_ok=False, cos_lr=True,
        close_mosaic=10, plots=True,
    )
    best = Path(model.trainer.best)
    print(f"\nBest checkpoint: {best}")

    trained = YOLO(str(best))
    metrics = trained.val(data=a.data, imgsz=a.imgsz, device=a.device, plots=False)
    summary = {
        "mAP50": round(float(metrics.box.map50), 4),
        "mAP50-95": round(float(metrics.box.map), 4),
        "precision": round(float(metrics.box.mp), 4),
        "recall": round(float(metrics.box.mr), 4),
        "per_class_mAP50-95": {trained.names[int(c)]: round(float(m), 4)
                               for c, m in zip(metrics.box.ap_class_index, metrics.box.maps[metrics.box.ap_class_index])},
        "classes": trained.names,
        "capabilities": model_capabilities(trained.names),
    }
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best, out)
    (out.with_suffix(".metrics.json")).write_text(json.dumps(summary, indent=2, default=str))
    print(json.dumps({k: v for k, v in summary.items() if k != "capabilities"}, indent=2, default=str))
    print(f"\nInstalled model -> {out}  (set model.weights to this path; it is the default)")

    if a.export:
        exported = YOLO(str(out)).export(format=a.export, imgsz=a.imgsz)
        print(f"Exported {a.export} model -> {exported}  (point model.weights at it to use it)")


if __name__ == "__main__":
    main()
