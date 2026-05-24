#!/usr/bin/env python3
"""
Parsea un log de tegrastats y calcula potencia media
Uso: python3 scripts/parse_tegrastats.py <log_file> [--power_mode MAXN]

Los valores en tegrastats son: CAMPO actual/promedio
Usamos el valor ACTUAL (primer número)
"""

import sys
import re
import argparse
import json

parser = argparse.ArgumentParser()
parser.add_argument("log_file", type=str)
parser.add_argument("--power_mode", type=str, default="unknown")
parser.add_argument("--engine", type=str, default="unknown")
args = parser.parse_args()

vdd_in       = []
vdd_cpu_gpu  = []
vdd_soc      = []
gpu_freq     = []
timestamps   = []

with open(args.log_file) as f:
    for line in f:
        # Timestamp
        ts = re.match(r'(\d{2}-\d{2}-\d{4} \d{2}:\d{2}:\d{2})', line)
        if ts:
            timestamps.append(ts.group(1))

        # VDD_IN actual/promedio → cogemos el actual
        m = re.search(r'VDD_IN (\d+)mW/\d+mW', line)
        if m:
            vdd_in.append(int(m.group(1)))

        # VDD_CPU_GPU_CV actual/promedio
        m = re.search(r'VDD_CPU_GPU_CV (\d+)mW/\d+mW', line)
        if m:
            vdd_cpu_gpu.append(int(m.group(1)))

        # VDD_SOC actual/promedio
        m = re.search(r'VDD_SOC (\d+)mW/\d+mW', line)
        if m:
            vdd_soc.append(int(m.group(1)))

        # GPU frequency %
        m = re.search(r'GR3D_FREQ (\d+)%', line)
        if m:
            gpu_freq.append(int(m.group(1)))

if not vdd_cpu_gpu:
    print("ERROR: No se encontraron datos de potencia")
    sys.exit(1)

# Ignorar primeras y últimas 3 lecturas (warmup/cooldown)
def trim(data):
    return data[3:-3] if len(data) > 6 else data

vdd_in_t      = trim(vdd_in)
vdd_cpu_gpu_t = trim(vdd_cpu_gpu)
vdd_soc_t     = trim(vdd_soc)
gpu_freq_t    = trim(gpu_freq)

avg_in      = sum(vdd_in_t)      / len(vdd_in_t)
avg_cpu_gpu = sum(vdd_cpu_gpu_t) / len(vdd_cpu_gpu_t)
avg_soc     = sum(vdd_soc_t)     / len(vdd_soc_t)
avg_gpu     = sum(gpu_freq_t)    / len(gpu_freq_t) if gpu_freq_t else 0

print(f"\n=== Resultados de potencia ===")
print(f"  Power mode:      {args.power_mode}")
print(f"  Engine:          {args.engine}")
print(f"  Muestras:        {len(vdd_cpu_gpu_t)}")
print(f"  Duración:        {timestamps[0]} → {timestamps[-1]}")
print(f"  VDD_IN:          {avg_in/1000:.2f} W  (total placa)")
print(f"  VDD_CPU_GPU_CV:  {avg_cpu_gpu/1000:.2f} W")
print(f"  VDD_SOC:         {avg_soc/1000:.2f} W")
print(f"  GPU freq media:  {avg_gpu:.1f}%")
print(f"  Total chip:      {(avg_cpu_gpu+avg_soc)/1000:.2f} W")

# Guardar JSON
summary = {
    "power_mode":    args.power_mode,
    "engine":        args.engine,
    "samples":       len(vdd_cpu_gpu_t),
    "vdd_in_w":      round(avg_in/1000, 2),
    "vdd_cpu_gpu_w": round(avg_cpu_gpu/1000, 2),
    "vdd_soc_w":     round(avg_soc/1000, 2),
    "total_chip_w":  round((avg_cpu_gpu+avg_soc)/1000, 2),
    "gpu_freq_pct":  round(avg_gpu, 1),
}

out = args.log_file.replace(".log", "_summary.json")
with open(out, "w") as f:
    json.dump(summary, f, indent=2)
print(f"\n  Guardado en: {out}")
