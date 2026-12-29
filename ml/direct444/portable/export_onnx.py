"""Export a complete fp32 checkpoint on a dynamic batch of 96 stickers."""

import argparse
import json
from pathlib import Path

import numpy as np
import onnx
from export import relations
from onnx import TensorProto, helper, numpy_helper


def convert(checkpoint, output, geometry):
    nodes, initializers = [], []

    def data(name, value):
        initializers.append(numpy_helper.from_array(np.asarray(value), name))
        return name

    def op(name, kind, *inputs, **attributes):
        nodes.append(helper.make_node(kind, inputs, [name], name=name, **attributes))
        return name

    with np.load(checkpoint, allow_pickle=False) as p:
        if bool(p.get("centre_frame", False)):
            raise ValueError("this exporter requires a fixed input frame")
        eye = data("colors", np.eye(6, dtype=np.float32))
        onehot = op("onehot", "Gather", eye, "stickers")
        x = op("encoded", "Flatten", onehot, axis=1)
        if bool(p.get("relations", False)):
            if not geometry:
                raise ValueError("full-cube models require --geometry")
            r = np.frombuffer(
                relations(json.loads(geometry.read_text())), dtype=np.uint8
            ).astype(np.int64)
            sites = r[:64].reshape(32, 2)
            a = op("s0", "Gather", "stickers", data("a", sites[:, 0]), axis=1)
            b = op("s1", "Gather", "stickers", data("b", sites[:, 1]), axis=1)
            first = op("s6", "Mul", a, data("six", np.int64(6)))
            code = op("code", "Add", first, b)
            index = op("site_index", "Add", code, data("offset", np.arange(32) * 36))
            orientation = op("orientation", "Gather", data("lut", r[64:]), index)
            labels = op("labels", "Concat", "stickers", orientation, axis=1)
            face = np.asarray(np.triu_indices(16, 1))
            i, j = np.concatenate(
                [face + 16 * k for k in range(6)]
                + [96 + np.asarray(np.triu_indices(32, 1))],
                axis=1,
            )
            left = op("left", "Gather", labels, data("i", i), axis=1)
            right = op("right", "Gather", labels, data("j", j), axis=1)
            same = op("same", "Equal", left, right)
            pairs = op("pairs", "Cast", same, to=TensorProto.FLOAT)
            x = op("features", "Concat", x, pairs, axis=1)

        def layer(src, base, number):
            key = base + str(number)
            y = op(key, "MatMul", src, data(key + ".weight", p[key + ".weight"].T))
            bn = base + str(number + 1)
            params = [
                data(bn + suffix, p[bn + suffix])
                for suffix in (".weight", ".bias", ".running_mean", ".running_var")
            ]
            return op(bn, "BatchNormalization", y, *params, epsilon=1e-5)

        x = op("body.2", "Relu", layer(x, "body.", 0))
        for block in range(int(p["blocks"])):
            base = f"body.{block + 3}.layers."
            h = op(base + "2", "Relu", layer(x, base, 0))
            residual = op(base + "sum", "Add", x, layer(h, base, 3))
            x = op(base + "out", "Relu", residual)
        head = op(
            "head",
            "Gemm",
            x,
            data("head.weight", p["head.weight"]),
            data("head.bias", p["head.bias"]),
            transB=1,
        )
        v = op("raw_value", "Gather", head, data("zero", np.int64(0)), axis=1)
        scaled = op("scaled", "Mul", v, data("eight", np.float32(8)))
        op("value", "Add", scaled, data("sixteen", np.float32(16)))
        op("policy", "Gather", head, data("actions", np.arange(1, 28)), axis=1)
    inp = helper.make_tensor_value_info("stickers", TensorProto.INT64, ["batch", 96])
    out = [
        helper.make_tensor_value_info("value", TensorProto.FLOAT, ["batch"]),
        helper.make_tensor_value_info("policy", TensorProto.FLOAT, ["batch", 27]),
    ]
    graph = helper.make_graph(nodes, "Cube444", [inp], out, initializer=initializers)
    model = helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid("", 17)],
        producer_name="cube444",
        ir_version=8,
    )
    onnx.checker.check_model(model)
    onnx.save(model, str(output))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--geometry", type=Path)
    args = parser.parse_args()
    if args.checkpoint.resolve() == args.output.resolve():
        parser.error("choose a separate destination")
    convert(args.checkpoint, args.output, args.geometry)
