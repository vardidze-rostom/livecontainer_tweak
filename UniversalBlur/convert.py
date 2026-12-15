"""Translate the pinned OpenVINO IR graphs to Core ML, retaining only attributes."""
import xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
import coremltools as ct
from coremltools.converters.mil import Builder as mb
import openvino as ov


def dims(s):
    return [int(i) for i in s.split(",") if i.strip()]


def convert(path):
    face = path.name.startswith("age")
    resnet = path.stem.endswith("0234")
    name = "Face" if face else "BodyResNet" if resnet else "Body"
    tree = ET.parse(path)
    weights = path.with_suffix(".bin").read_bytes()
    nodes = {n.get("id"): n for n in tree.findall("layers/layer")}
    edges = {}
    for e in tree.findall("edges/edge"):
        edges.setdefault(e.get("to-layer"), {})[int(e.get("to-port"))] = e.get("from-layer")
    shape = dims(nodes["0"].find("data").get("shape"))

    @mb.program(input_specs=[mb.TensorSpec(shape=shape)], opset_version=ct.target.iOS16)
    def graph(pixels):
        cache = {"0": pixels}

        def build(key):
            if key in cache:
                return cache[key]
            node = nodes[key]
            op = node.get("type")
            data = node.find("data")
            args = [build(k) for _, k in sorted(edges.get(key, {}).items())]
            if op == "Const":
                dtype = {"f16": np.float16, "i64": np.int64}[data.get("element_type")]
                value = np.frombuffer(weights, dtype, int(data.get("size")) // np.dtype(dtype).itemsize,
                                      int(data.get("offset"))).reshape(dims(data.get("shape")))
            elif op == "Convert":
                value = args[0].astype(np.float32)
            elif op in ("Add", "Subtract", "Multiply"):
                value = {"Add": mb.add, "Subtract": mb.sub, "Multiply": mb.mul}[op](x=args[0], y=args[1])
            elif op in ("Convolution", "MaxPool"):
                pad = np.array([dims(data.get(k)) for k in ("pads_begin", "pads_end")]).T.flatten().tolist()
                opts = dict(x=args[0], strides=dims(data.get("strides")), pad_type="custom", pad=pad)
                if op == "Convolution":
                    value = mb.conv(**opts, weight=args[1], dilations=dims(data.get("dilations")))
                else:
                    value = mb.max_pool(**opts, kernel_sizes=dims(data.get("kernel")),
                                        ceil_mode=data.get("rounding_type") == "ceil")
            elif op == "Concat":
                value = mb.concat(values=args, axis=int(data.get("axis")))
            elif op == "ReduceMean":
                value = mb.reduce_mean(x=args[0], axes=args[1].tolist(), keep_dims=True)
            elif op == "Reshape":
                value = mb.reshape(x=args[0], shape=[int(d.text) for d in node.findall("output/port/dim")])
            elif op == "MatMul":
                value = mb.linear(x=args[0], weight=args[1])
            elif op == "ReduceMax":
                value = mb.reduce_max(x=args[0], axes=args[1].tolist(), keep_dims=data.get("keep_dims") == "true")
            elif op == "SoftMax":
                value = mb.softmax(x=args[0], axis=int(data.get("axis")))
            else:
                value = {"ReLU": mb.relu, "Sigmoid": mb.sigmoid}[op](x=args[0])
            cache[key] = value
            return value
        if resnet:
            # First attribute head. Gather 405 selects the positive class.
            return mb.reshape(x=build("400"), shape=[2], name="scores")
        return mb.reshape(x=build("80" if face else "499"), shape=[2 if face else 8], name="scores")

    model = ct.convert(graph, minimum_deployment_target=ct.target.iOS16,
                       inputs=[ct.ImageType(name="pixels", shape=shape, color_layout=ct.colorlayout.BGR)],
                       compute_precision=ct.precision.FLOAT16, compute_units=ct.ComputeUnit.CPU_ONLY)
    model.save(name + ".mlpackage")
    from PIL import Image
    ref = ov.Core().compile_model(str(path), "CPU", {"INFERENCE_PRECISION_HINT": "f32"})
    for seed in range(3):
        rgb = np.random.default_rng(seed).integers(0, 256, (*shape[2:], 3), dtype=np.uint8)
        out = ref([rgb[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32)])
        expected = next(x.flatten() for k, x in out.items() if ("prob" in k.names if face else x.size == (7 if resnet else 8)))
        actual = model.predict({"pixels": Image.fromarray(rgb)})["scores"].flatten()
        if resnet:
            expected = np.array([1-expected[0], expected[0]])
        print(name, np.max(abs(actual - expected)))
        np.testing.assert_allclose(actual, expected, atol=.02)


for line in Path(__file__).with_name("checksums").read_text().splitlines():
    xml = Path(line.split()[1])
    if xml.suffix == ".xml":
        convert(xml)
