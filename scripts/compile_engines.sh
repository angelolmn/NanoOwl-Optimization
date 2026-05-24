#!/bin/bash
# Compila un engine TensorRT para NanoOWL
# Uso: bash scripts/compile_engines.sh <fp16|int8> <384|768>
#
# Ejemplos:
#   bash scripts/compile_engines.sh fp16 384
#   bash scripts/compile_engines.sh int8 768

set -e

PRECISION=${1:-fp16}
IMAGE_SIZE=${2:-384}
OUTPUT=/workspace/engines/owl_${PRECISION}_${IMAGE_SIZE}.engine

if [[ "$PRECISION" == "fp16" ]]; then
    FP16=1; INT8=0
elif [[ "$PRECISION" == "int8" ]]; then
    FP16=0; INT8=1
else
    echo "ERROR: precisión debe ser fp16 o int8"
    exit 1
fi

echo "Compilando engine: $PRECISION + ${IMAGE_SIZE}x${IMAGE_SIZE}"

python3 -m nanoowl.build_image_encoder_engine \
    --model_name google/owlvit-base-patch32 \
    --fp16_mode $FP16 \
    --int8_mode $INT8 \
    --image_size $IMAGE_SIZE \
    $OUTPUT

mkdir -p /workspace/results/${ENGINE_NAME}

echo "Engine guardado en: $OUTPUT"
