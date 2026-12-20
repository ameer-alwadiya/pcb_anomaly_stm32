"""MCU budget report: flash, tensor-arena lower bound and the TFLM ops to register."""
from __future__ import annotations

import numpy as np


RESOLVER = {"CONV_2D": "AddConv2D", "DEPTHWISE_CONV_2D": "AddDepthwiseConv2D",
            "RESIZE_NEAREST_NEIGHBOR": "AddResizeNearestNeighbor", "LOGISTIC": "AddLogistic",
            "QUANTIZE": "AddQuantize", "DEQUANTIZE": "AddDequantize", "RELU": "AddRelu",
            "RELU6": "AddRelu6", "TRANSPOSE_CONV": "AddTransposeConv",
            "FULLY_CONNECTED": "AddFullyConnected", "RESHAPE": "AddReshape", "ADD": "AddAdd",
            "MUL": "AddMul", "PAD": "AddPad", "AVERAGE_POOL_2D": "AddAveragePool2D",
            "MAX_POOL_2D": "AddMaxPool2D"}


def _op_details(interp):
    try:
        return interp._get_ops_details()
    except Exception as exc:  # private API: may change between TF versions
        print("Could not read op details:", exc)
        return []


def mcu_report(interp, input_index: int, model_bytes: int) -> dict:
    ops = _op_details(interp)
    tdet = {t["index"]: t for t in interp.get_tensor_details()}
    acts = {input_index}
    for op in ops:
        acts.update(int(i) for i in op["outputs"])

    def nbytes(i):
        t = tdet[i]
        return int(np.prod(t["shape"])) * np.dtype(t["dtype"]).itemsize

    peak, peak_op = 0, None
    for op in ops:
        ids = {int(i) for i in list(op["inputs"]) + list(op["outputs"]) if int(i) >= 0 and int(i) in acts}
        used = sum(nbytes(i) for i in ids)
        if used > peak:
            peak, peak_op = used, op["op_name"]

    used_ops = sorted({op["op_name"] for op in ops})
    print(f"Model flash size        : {model_bytes / 1024:.1f} KB   (H747 internal flash: 2 MB)")
    print(f"Tensor arena (lower bnd): {peak / 1024:.1f} KB, peak at op {peak_op}   "
          "(H747 internal RAM: about 1 MB across several banks)")
    print(f"Suggested arena to try  : {int(peak * 1.5 / 1024) + 16} KB, "
          "then shrink using arena_used_bytes() on the board")
    print("\nOps in model:", used_ops)
    print(f"\nC++ resolver:\n  static tflite::MicroMutableOpResolver<{len(used_ops)}> resolver;")
    for o in used_ops:
        print(f"  resolver.{RESOLVER.get(o, 'TODO_' + o)}();")
    return {"arena_est": int(peak), "peak_op": peak_op, "ops": used_ops}
