#!/usr/bin/env python3
"""
Evaluación de precisión (mAP) sobre COCO val2017
Uso: python3 src/evaluate_coco.py <engine> [--threshold 0.1] [--max_images 5000]

Ejemplos:
  python3 src/evaluate_coco.py engines/owl_fp16_384.engine
  python3 src/evaluate_coco.py engines/owl_fp16_384.engine --threshold 0.1 --max_images 500
"""

import argparse
import json
import time
import csv
from pathlib import Path
from collections import defaultdict
import torch
from PIL import Image
from nanoowl.owl_predictor import OwlPredictor

# ── Configuración ───────────────────────────────────────────
IMAGES_DIR   = "/workspace/data/coco/val2017"
ANNOT_FILE   = "/workspace/data/coco/annotations/instances_val2017.json"
MODEL_NAME   = "google/owlvit-base-patch32"

LABELS = [
    "a person",
    "a car",
    "a chair",
    "a book",
    "a bottle",
    "a traffic light",
]

COCO_CATEGORIES = {
    "a person":        "person",
    "a car":           "car",
    "a chair":         "chair",
    "a book":          "book",
    "a bottle":        "bottle",
    "a traffic light": "traffic light",
}
# ────────────────────────────────────────────────────────────

def compute_iou(box1, box2):
    """Calcula IoU entre dos boxes [x1,y1,x2,y2]"""
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union = area1 + area2 - intersection

    return intersection / union if union > 0 else 0.0


def compute_ap(precisions, recalls):
    """Calcula Average Precision usando interpolación de 11 puntos"""
    ap = 0.0
    for t in [i / 10.0 for i in range(11)]:
        prec = [p for p, r in zip(precisions, recalls) if r >= t]
        ap += max(prec) if prec else 0.0
    return ap / 11.0


def evaluate(engine_path, threshold, max_images):

    engine_name = Path(engine_path).stem
    results_dir = Path(f"/workspace/results/{engine_name}/coco")
    results_dir.mkdir(parents=True, exist_ok=True)

    print(f"Engine:     {engine_path}")
    print(f"Threshold:  {threshold}")
    print(f"Max images: {max_images}")
    print(f"Resultados: {results_dir}")

    # Cargar anotaciones COCO
    print("\nCargando anotaciones COCO...")
    with open(ANNOT_FILE) as f:
        coco = json.load(f)

    # Mapa categoría nombre → id COCO
    cat_name_to_id = {c['name']: c['id'] for c in coco['categories']}
    cat_id_to_name = {c['id']: c['name'] for c in coco['categories']}

    # Nuestras categorías → ids COCO
    label_to_coco_id = {
        label: cat_name_to_id[coco_name]
        for label, coco_name in COCO_CATEGORIES.items()
    }

    # Ground truth por imagen y categoría
    gt_by_image = defaultdict(lambda: defaultdict(list))
    for ann in coco['annotations']:
        coco_name = cat_id_to_name.get(ann['category_id'])
        if coco_name in COCO_CATEGORIES.values():
            x, y, w, h = ann['bbox']
            box = [x, y, x + w, y + h]
            gt_by_image[ann['image_id']][ann['category_id']].append(box)

    # Lista de imágenes
    images = coco['images'][:max_images]
    print(f"Imágenes a evaluar: {len(images)}")

    # Cargar engine
    print("\nCargando engine...")
    engine_name = Path(engine_path).stem
    image_size = int(engine_name.split("_")[-1])

    predictor = OwlPredictor(MODEL_NAME, image_encoder_engine=engine_path, image_size=image_size)
    text_encodings = predictor.encode_text(LABELS)
    print("Engine cargado OK\n")

    # Predicciones por categoría para calcular AP
    all_predictions = defaultdict(list)  # label → [(score, tp)]
    all_gt_counts   = defaultdict(int)   # label → total gt boxes

    total_time = 0.0
    processed  = 0

    csv_path = results_dir / "predictions.csv"
    csv_file = open(csv_path, "w", newline="")
    writer   = csv.writer(csv_file)
    writer.writerow(["image_id", "label", "score", "x1", "y1", "x2", "y2",
                     "tp", "inference_ms"])

    for i, img_info in enumerate(images):
        img_path = Path(IMAGES_DIR) / img_info['file_name']
        if not img_path.exists():
            continue

        image  = Image.open(img_path).convert("RGB")
        img_w, img_h = image.size
        img_id = img_info['id']

        t0 = time.perf_counter()
        output = predictor.predict(
            image=image,
            text=LABELS,
            text_encodings=text_encodings,
            threshold=threshold
        )
        t1 = time.perf_counter()
        inference_ms = (t1 - t0) * 1000
        total_time += inference_ms
        processed  += 1

        # Contar ground truth para este engine
        for label, coco_name in COCO_CATEGORIES.items():
            coco_id = cat_name_to_id[coco_name]
            all_gt_counts[label] += len(gt_by_image[img_id][coco_id])

        # Evaluar predicciones
        boxes  = output.boxes.tolist()  if len(output.boxes)  > 0 else []
        scores = output.scores.tolist() if len(output.scores) > 0 else []
        labels = output.labels.tolist() if len(output.labels) > 0 else []

        for box, score, label_idx in zip(boxes, scores, labels):
            label    = LABELS[label_idx]
            coco_id  = label_to_coco_id[label]

            x1, y1, x2, y2 = box[0], box[1], box[2], box[3]
            pred_box = [x1, y1, x2, y2]

            # Comprobar si es TP (IoU > 0.5 con algún GT)
            gt_boxes = gt_by_image[img_id][coco_id]
            tp = 0
            for gt_box in gt_boxes:
                if compute_iou(pred_box, gt_box) >= 0.5:
                    tp = 1
                    break

            all_predictions[label].append((score, tp))
            writer.writerow([img_id, label, f"{score:.4f}",
                             f"{x1:.1f}", f"{y1:.1f}", f"{x2:.1f}", f"{y2:.1f}",
                             tp, f"{inference_ms:.2f}"])

        if (i + 1) % 100 == 0:
            avg_fps = 1000 / (total_time / processed)
            print(f"[{i+1:4d}/{len(images)}] FPS medio: {avg_fps:.1f}")

    csv_file.close()

    # Calcular AP por categoría
    print("\n=== Resultados ===")
    ap_scores = {}
    for label in LABELS:
        preds = sorted(all_predictions[label], key=lambda x: -x[0])
        tp_cumsum = 0
        precisions = []
        recalls    = []
        n_gt = all_gt_counts[label]

        for j, (score, tp) in enumerate(preds):
            tp_cumsum += tp
            precisions.append(tp_cumsum / (j + 1))
            recalls.append(tp_cumsum / n_gt if n_gt > 0 else 0)

        ap = compute_ap(precisions, recalls) if preds else 0.0
        ap_scores[label] = ap
        print(f"  {label:<20} AP={ap:.4f}  GT={n_gt}  Preds={len(preds)}")

    mAP = sum(ap_scores.values()) / len(ap_scores)
    avg_ms  = total_time / processed if processed > 0 else 0
    avg_fps = 1000 / avg_ms if avg_ms > 0 else 0

    print(f"\n  mAP:           {mAP:.4f}")
    print(f"  FPS medio:     {avg_fps:.1f}")
    print(f"  Latencia media:{avg_ms:.2f} ms")
    print(f"  Imágenes:      {processed}")

    # Guardar resumen
    summary = {
        "engine":     engine_path,
        "threshold":  threshold,
        "images":     processed,
        "mAP":        round(mAP, 4),
        "fps":        round(avg_fps, 1),
        "latency_ms": round(avg_ms, 2),
        "ap_per_label": {l: round(v, 4) for l, v in ap_scores.items()}
    }
    summary_path = results_dir / "summary.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nResumen guardado en: {summary_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("engine", type=str)
    parser.add_argument("--threshold",  type=float, default=0.1)
    parser.add_argument("--max_images", type=int,   default=5000)
    args = parser.parse_args()

    evaluate(args.engine, args.threshold, args.max_images)
