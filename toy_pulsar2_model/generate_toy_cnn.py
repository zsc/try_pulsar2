#!/usr/bin/env python3
from __future__ import annotations

import io
import tarfile
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


def _build_toy_cnn_model() -> onnx.ModelProto:
    rng = np.random.default_rng(0)

    input_name = "input"
    output_name = "output"
    input_shape = [1, 3, 32, 32]

    conv1_weight = (rng.standard_normal((8, 3, 3, 3), dtype=np.float32) * 0.1).astype(
        np.float32
    )
    conv1_bias = (rng.standard_normal((8,), dtype=np.float32) * 0.01).astype(np.float32)

    conv2_weight = (rng.standard_normal((16, 8, 3, 3), dtype=np.float32) * 0.1).astype(
        np.float32
    )
    conv2_bias = (rng.standard_normal((16,), dtype=np.float32) * 0.01).astype(np.float32)

    # Gemm expects: A[M, K] * B[K, N] + C[N]
    fc_weight = (rng.standard_normal((16, 10), dtype=np.float32) * 0.1).astype(
        np.float32
    )
    fc_bias = (rng.standard_normal((10,), dtype=np.float32) * 0.01).astype(np.float32)

    nodes = [
        helper.make_node(
            "Conv",
            [input_name, "conv1_w", "conv1_b"],
            ["x1"],
            name="Conv_0",
            pads=[1, 1, 1, 1],
        ),
        helper.make_node("Relu", ["x1"], ["x2"], name="Relu_1"),
        helper.make_node(
            "MaxPool",
            ["x2"],
            ["x3"],
            name="MaxPool_2",
            kernel_shape=[2, 2],
            strides=[2, 2],
        ),
        helper.make_node(
            "Conv",
            ["x3", "conv2_w", "conv2_b"],
            ["x4"],
            name="Conv_3",
            pads=[1, 1, 1, 1],
        ),
        helper.make_node("Relu", ["x4"], ["x5"], name="Relu_4"),
        helper.make_node("GlobalAveragePool", ["x5"], ["x6"], name="GlobalAveragePool_5"),
        helper.make_node("Flatten", ["x6"], ["x7"], name="Flatten_6", axis=1),
        helper.make_node("Gemm", ["x7", "fc_w", "fc_b"], [output_name], name="Gemm_7"),
    ]

    initializers = [
        numpy_helper.from_array(conv1_weight, name="conv1_w"),
        numpy_helper.from_array(conv1_bias, name="conv1_b"),
        numpy_helper.from_array(conv2_weight, name="conv2_w"),
        numpy_helper.from_array(conv2_bias, name="conv2_b"),
        numpy_helper.from_array(fc_weight, name="fc_w"),
        numpy_helper.from_array(fc_bias, name="fc_b"),
    ]

    graph = helper.make_graph(
        nodes=nodes,
        name="toy_cnn",
        inputs=[helper.make_tensor_value_info(input_name, TensorProto.FLOAT, input_shape)],
        outputs=[helper.make_tensor_value_info(output_name, TensorProto.FLOAT, [1, 10])],
        initializer=initializers,
    )

    # Match common toolchain expectations: opset 10 + IR v6.
    model = helper.make_model(graph, opset_imports=[helper.make_operatorsetid("", 10)])
    model.ir_version = 6
    onnx.checker.check_model(model)
    return model


def _write_calib_tar(calib_tar_path: Path, num_samples: int) -> None:
    rng = np.random.default_rng(123)
    input_shape = (1, 3, 32, 32)

    calib_tar_path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(calib_tar_path, "w") as tar:
        for index in range(num_samples):
            sample = rng.standard_normal(input_shape, dtype=np.float32).astype(np.float32)
            buffer = io.BytesIO()
            np.save(buffer, sample)
            buffer.seek(0)

            info = tarfile.TarInfo(name=f"{index:04d}.npy")
            info.size = len(buffer.getbuffer())
            tar.addfile(info, fileobj=buffer)


def main() -> None:
    base_dir = Path(__file__).resolve().parent
    model_path = base_dir / "model" / "toy_cnn.onnx"
    calib_tar_path = base_dir / "dataset" / "calib_npy.tar"

    model_path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(_build_toy_cnn_model(), model_path)

    _write_calib_tar(calib_tar_path, num_samples=8)

    print(f"ONNX model: {model_path}")
    print(f"Calibration tar: {calib_tar_path}")


if __name__ == "__main__":
    main()

