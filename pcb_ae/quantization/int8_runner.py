"""Device-faithful INT8 inference with the TFLite interpreter."""
from __future__ import annotations

import numpy as np
import tensorflow as tf


class Int8Runner:
    """Mimics the device: quantised frame in, quantised reconstruction out."""

    def __init__(self, tflite_bytes: bytes):
        # plain reference kernels (no XNNPACK delegate): closer to what TFLM runs
        self.interp = tf.lite.Interpreter(
            model_content=tflite_bytes,
            experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES)
        self.interp.allocate_tensors()
        self.inp = self.interp.get_input_details()[0]
        self.out = self.interp.get_output_details()[0]
        self.s_in, self.zp_in = self.inp["quantization"]
        self.s_out, self.zp_out = self.out["quantization"]
        print(f"input : dtype={self.inp['dtype'].__name__}  scale={self.s_in:.9g}  zero_point={self.zp_in}")
        print(f"output: dtype={self.out['dtype'].__name__}  scale={self.s_out:.9g}  zero_point={self.zp_out}")

    def quantize_input(self, x: np.ndarray) -> np.ndarray:
        return np.clip(np.round(x / self.s_in + self.zp_in), -128, 127).astype(np.int8)

    def run(self, X: np.ndarray):
        """Return dequantised (input, reconstruction) arrays."""
        xs, ys = [], []
        for x in X:
            xq = self.quantize_input(x)
            self.interp.set_tensor(self.inp["index"], xq[None])
            self.interp.invoke()
            yq = self.interp.get_tensor(self.out["index"])[0]
            xs.append((xq.astype(np.float32) - self.zp_in) * self.s_in)
            ys.append((yq.astype(np.float32) - self.zp_out) * self.s_out)
        return np.stack(xs), np.stack(ys)
