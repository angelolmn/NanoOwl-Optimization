#!/bin/bash
# Descarga la imagen nanoowl para Jetson Orin Nano con JetPack 6
#
# REQUISITO PREVIO: jetson-containers instalado
# https://github.com/dusty-nv/jetson-containers

set -e

if [ ! -d "$HOME/jetson-containers" ]; then
    echo "ERROR: jetson-containers no encontrado en $HOME/jetson-containers"
    echo "Instálalo desde: https://github.com/dusty-nv/jetson-containers"
    exit 1
fi

echo "Descargando imagen nanoowl..."
cd $HOME/jetson-containers
docker pull $(./autotag nanoowl)

echo ""
echo "Imagen lista. Ejecuta: bash scripts/run.sh"
