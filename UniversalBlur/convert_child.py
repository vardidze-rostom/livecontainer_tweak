"""Translate the FairFace ResNet-34 age/gender/race ONNX model to Core ML."""
import sys

import numpy as np
import onnx
from onnx import numpy_helper
import coremltools as ct
from coremltools.converters.mil import Builder as mb

src, out = sys.argv[1:3]
model = onnx.load(src)
graph = model.graph
init = {i.name: numpy_helper.to_array(i).astype(np.float32) for i in graph.initializer}

@mb.program(input_specs=[mb.TensorSpec(shape=(1, 3, 224, 224))], opset_version=ct.target.iOS16)
def prog(pixels):
    env = {'input': pixels}
    for node in graph.node:
        op = node.op_type
        args = [env[x] if x in env else init.get(x) for x in node.input]
        attrs = {a.name: onnx.helper.get_attribute_value(a) for a in node.attribute}
        if op == 'Conv':
            pads = attrs.get('pads', [0, 0, 0, 0])
            y = mb.conv(x=args[0], weight=np.ascontiguousarray(args[1]),
                        bias=np.ascontiguousarray(args[2]) if len(args) > 2 else None,
                        strides=attrs.get('strides', [1, 1]),
                        dilations=attrs.get('dilations', [1, 1]),
                        pad_type='custom' if any(pads) else 'valid',
                        pad=list(pads) if any(pads) else None,
                        groups=attrs.get('group', 1))
        elif op == 'Relu':
            y = mb.relu(x=args[0])
        elif op == 'MaxPool':
            pads = attrs.get('pads', [0, 0, 0, 0])
            y = mb.max_pool(x=args[0], kernel_sizes=attrs['kernel_shape'],
                            strides=attrs.get('strides', [1, 1]),
                            pad_type='custom' if any(pads) else 'valid',
                            pad=list(pads) if any(pads) else None,
                            ceil_mode=attrs.get('ceil_mode', 0) == 1)
        elif op == 'Add':
            y = mb.add(x=args[0], y=args[1])
        elif op == 'GlobalAveragePool':
            y = mb.reduce_mean(x=args[0], axes=[2, 3], keep_dims=True)
        elif op == 'Flatten':
            y = mb.reshape(x=args[0], shape=[1, 512])
        elif op == 'Gemm':
            w = args[1] if attrs.get('transB', 0) else args[1].T
            y = mb.linear(x=args[0], weight=np.ascontiguousarray(w),
                          bias=np.ascontiguousarray(args[2]))
        else:
            raise RuntimeError(op)
        env[node.output[0]] = y
    return mb.reshape(x=env[graph.output[0].name], shape=[18], name='scores')

ml = ct.convert(prog, minimum_deployment_target=ct.target.iOS16,
    inputs=[ct.ImageType(name='pixels', shape=(1, 3, 224, 224), color_layout=ct.colorlayout.RGB,
                         scale=1 / 127.5, bias=[-1.0, -1.0, -1.0])],
    compute_precision=ct.precision.FLOAT16, compute_units=ct.ComputeUnit.CPU_ONLY)
ml.save(out)
print('saved', out)
