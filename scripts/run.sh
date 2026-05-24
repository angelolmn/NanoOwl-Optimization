#!/bin/bash
# Lanza el contenedor nanoowl con el repositorio montado

set -e

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

if [ ! -d "$HOME/jetson-containers" ]; then
    echo "ERROR: jetson-containers no encontrado"
    echo "Ejecuta primero: bash scripts/setup.sh"
    exit 1
fi

cd $HOME/jetson-containers

./run.sh \
    -v $REPO_DIR:/workspace \
    $(./autotag nanoowl) \
    bash -c "
        echo 'Aplicando parches...'
        cp /workspace/src/patches/owl_predictor.py /opt/nanoowl/nanoowl/owl_predictor.py
        cp /workspace/src/patches/build_image_encoder_engine.py /opt/nanoowl/nanoowl/build_image_encoder_engine.py
        echo 'Parches aplicados OK'
        bash
    "
