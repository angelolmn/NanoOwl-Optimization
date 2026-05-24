#!/bin/bash
# Descarga el dataset COCO val2017 y sus anotaciones
# Uso: bash scripts/download_coco.sh

set -e

DATA_DIR="/workspace/data/coco"
mkdir -p $DATA_DIR


wget $DATA_DIR/val2017.zip http://images.cocodataset.org/zips/val2017.zip
unzip $DATA_DIR/val2017.zip $DATA_DIR/
rm $DATA_DIR/val2017.zip

wget $DATA_DIR/annotations.zip \
    http://images.cocodataset.org/annotations/annotations_trainval2017.zip
unzip $DATA_DIR/annotations.zip $DATA_DIR/
rm $DATA_DIR/annotations.zip
