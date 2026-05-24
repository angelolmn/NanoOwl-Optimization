# SPDX-FileCopyrightText: Copyright (c) 2023 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import argparse
from .owl_predictor import OwlPredictor

if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument("output_path", type=str)
    parser.add_argument("--model_name", type=str, default="google/owlvit-base-patch32")
    parser.add_argument("--fp16_mode", type=int, default=1)
    parser.add_argument("--int8_mode", type=int, default=0)
    parser.add_argument("--image_size", type=int, default=384)
    parser.add_argument("--onnx_opset", type=int, default=16)
    args = parser.parse_args()

    predictor = OwlPredictor(
        model_name=args.model_name,
        image_size=args.image_size
    )

    predictor.build_image_encoder_engine(
        args.output_path,
        fp16_mode=bool(args.fp16_mode),
        int8_mode=bool(args.int8_mode),
        onnx_opset=args.onnx_opset
    )
