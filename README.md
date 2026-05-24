# NanoOWL on Jetson Orin Nano

Optimization and evaluation of NanoOWL (OWL-ViT with TensorRT) on NVIDIA Jetson Orin Nano with JetPack 6.

## Requirements

- Jetson Orin Nano with JetPack 6
- [jetson-containers](https://github.com/dusty-nv/jetson-containers) installed in `$HOME/jetson-containers`

## Setup

Download the NanoOWL container image:

```bash
bash scripts/setup.sh
```

Launch the container with the repository mounted at `/workspace`:

```bash
bash scripts/run.sh
```

The container automatically applies the patches in `src/patches/` to the original NanoOWL source.

## Compile engines

Inside the container:

```bash
# Options: <fp16|int8> <384|768>
bash scripts/compile_engines.sh fp16 768
bash scripts/compile_engines.sh int8 384
```

Compiled engines are saved to `engines/` and are not tracked by git.

## Evaluate precision (COCO val2017)

Download COCO val2017 first:

```bash
bash scripts/download_coco.sh
```

Run evaluation inside the container:

```bash
python3 src/evaluate_coco.py engines/owl_fp16_768.engine
python3 src/evaluate_coco.py engines/owl_fp16_768.engine --max_images 1000
```

Results are saved to `results/<engine_name>/coco/summary.json`.

## Run inference on video

```bash
python3 src/process_video.py data/video/input.mp4 --labels data/labels/coche.txt --threshold 0.15
```

Labels file is a plain text file with one label per line. Output video is saved to `results/<engine_name>/video/`.


## Repository structure

```
engines/          compiled TRT engines (not tracked)
data/
  labels/         label files for inference
  video/          input videos (not tracked)
results/          inference and evaluation outputs
scripts/          setup, run, compile, download
src/
  patches/        modified NanoOWL source files
  evaluate_coco.py
  process_video.py
  inspect_frame.py
```
