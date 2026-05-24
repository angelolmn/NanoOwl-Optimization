#!/usr/bin/env python3
"""
Inferencia NanoOWL sobre video
Uso: python3 src/process_video.py <input> [opciones]

Ejemplos:
  python3 src/process_video.py data/video/frag1.mp4
  python3 src/process_video.py data/video/frag1.mp4 --labels data/labels/coche.txt
  python3 src/process_video.py data/video/frag1.mp4 --engine engines/owl_fp16_384.engine --threshold 0.15
"""

import time
import csv
import argparse
import numpy as np
from pathlib import Path
import cv2
from PIL import Image, ImageDraw
from nanoowl.owl_predictor import OwlPredictor

DEFAULT_ENGINE = "/workspace/engines/owl_fp16_768.engine"
MODEL_NAME     = "google/owlvit-base-patch32"

PALETTE = [
    (255, 50, 50), (50, 150, 255), (255, 255, 0), (50, 255, 50), (255, 140, 0),
    (180, 0, 255), (255, 150, 200), (100, 100, 100), (0, 220, 220), (255, 80, 255),
]

def load_labels(labels_file):
    with open(labels_file) as f:
        labels = [line.strip() for line in f if line.strip()]
    return labels

def process(input_path, engine_path, labels_file, threshold):

    input_path  = Path(input_path)
    engine_name = Path(engine_path).stem
    image_size  = int(engine_name.split("_")[-1])

    # Cargar labels
    if labels_file:
        labels = load_labels(labels_file)
        labels_name = Path(labels_file).stem
    else:
        labels = [
            "a person", "a car", "a chair",
            "a book", "a bottle", "a traffic light",
        ]
        labels_name = "default"

    colors = {label: PALETTE[i % len(PALETTE)] for i, label in enumerate(labels)}

    # Carpeta de salida
    results_dir = Path("/workspace/results") / engine_name / "video"
    results_dir.mkdir(parents=True, exist_ok=True)

    print(f"Input:      {input_path}")
    print(f"Engine:     {engine_path}")
    print(f"Labels:     {labels}")
    print(f"Threshold:  {threshold}\n")

    # Cargar engine
    print("Cargando engine...")
    predictor = OwlPredictor(
        MODEL_NAME,
        image_encoder_engine=engine_path,
        image_size=image_size
    )
    text_encodings = predictor.encode_text(labels)
    print("Engine cargado OK\n")

    # Abrir video
    cap    = cv2.VideoCapture(str(input_path))
    fps_v  = cap.get(cv2.CAP_PROP_FPS)
    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total  = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    out_name = f"{input_path.stem}_{labels_name}_result.mp4"
    out_path = results_dir / out_name
    writer   = cv2.VideoWriter(
        str(out_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps_v, (width, height)
    )
    print(f"Video: {width}x{height} @ {fps_v}fps — {total} frames\n")

    # CSV
    csv_path = results_dir / f"{input_path.stem}_{labels_name}_detections.csv"
    csv_file = open(csv_path, "w", newline="")
    csv_writer = csv.writer(csv_file)
    csv_writer.writerow(["frame", "label", "score", "x1", "y1", "x2", "y2", "inference_ms"])

    total_time = 0.0
    frame_idx  = 0

    while True:
        ret, frame_bgr = cap.read()
        if not ret:
            break

        image = Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))

        t0 = time.perf_counter()
        output = predictor.predict(
            image=image,
            text=labels,
            text_encodings=text_encodings,
            threshold=threshold
        )
        t1 = time.perf_counter()
        inference_ms = (t1 - t0) * 1000
        total_time  += inference_ms

        # Dibujar detecciones
        draw = ImageDraw.Draw(image)
        for box, score, label_idx in zip(output.boxes, output.scores, output.labels):
            label = labels[label_idx]
            color = colors[label]
            x1, y1, x2, y2 = [int(v) for v in box]
            draw.rectangle([x1, y1, x2, y2], outline=color, width=3)
            draw.text((x1, max(0, y1 - 15)), f"{label} {score:.2f}", fill=color)
            csv_writer.writerow([frame_idx, label, f"{score:.4f}",
                                 x1, y1, x2, y2, f"{inference_ms:.2f}"])

        fps = 1000 / inference_ms if inference_ms > 0 else 0
        draw.text((10, 10), f"FPS: {fps:.1f}  {frame_idx+1}/{total}", fill=(255, 255, 255))

        writer.write(cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR))

        frame_idx += 1
        if frame_idx % 30 == 0:
            avg_fps = 1000 / (total_time / frame_idx)
            print(f"[{frame_idx:4d}/{total}] FPS: {avg_fps:.1f}  Det: {len(output.boxes)}")

    cap.release()
    writer.release()
    csv_file.close()

    avg_ms = total_time / frame_idx if frame_idx > 0 else 0
    print(f"\n✅ Procesado completo")
    print(f"   Frames:         {frame_idx}")
    print(f"   FPS medio:      {1000/avg_ms:.1f}")
    print(f"   Latencia media: {avg_ms:.2f} ms")
    print(f"   Video:          {out_path}")
    print(f"   CSV:            {csv_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("input",        type=str)
    parser.add_argument("--engine",     type=str,   default=DEFAULT_ENGINE)
    parser.add_argument("--labels",     type=str,   default=None)
    parser.add_argument("--threshold",  type=float, default=0.1)
    args = parser.parse_args()

    process(args.input, args.engine, args.labels, args.threshold)
