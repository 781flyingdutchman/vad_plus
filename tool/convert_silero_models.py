#!/usr/bin/env python3
"""Convert silero_vad_v6.onnx into Core ML (.mlmodelc) and Android FP16 binary (.bin) assets.

Run via:
  uv run --python 3.11 --with coremltools --with onnx --with onnxruntime \
    python3 tool/convert_silero_models.py
"""

from __future__ import annotations

import os
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import coremltools as ct
from coremltools.converters.mil import Builder as mb
import numpy as np
import onnx
from onnx import numpy_helper
import onnxruntime as ort

MAGIC = 0x56414436  # "VAD6"
VERSION = 1
FLAG_FP16 = 1

TENSOR_ORDER = [
    "stft.forward_basis_buffer",
    "encoder.0.reparam_conv.weight",
    "encoder.0.reparam_conv.bias",
    "encoder.1.reparam_conv.weight",
    "encoder.1.reparam_conv.bias",
    "encoder.2.reparam_conv.weight",
    "encoder.2.reparam_conv.bias",
    "encoder.3.reparam_conv.weight",
    "encoder.3.reparam_conv.bias",
    "decoder.rnn.weight_ih",
    "decoder.rnn.weight_hh",
    "decoder.rnn.bias_ih",
    "decoder.rnn.bias_hh",
    "decoder.decoder.2.weight",
    "decoder.decoder.2.bias",
]


def extract_branch(graph: onnx.GraphProto) -> dict[str, np.ndarray]:
    weights: dict[str, np.ndarray] = {}
    for node in graph.node:
        if node.op_type != "Constant":
            continue
        for attr in node.attribute:
            if attr.name != "value":
                continue
            arr = np.array(numpy_helper.to_array(attr.t), dtype=np.float32, copy=True)
            out_name = node.output[0]
            if arr.size > 8 or "bias" in out_name:
                key = out_name.split("__Inline_0__")[-1]
                weights[key] = arr
    missing = [k for k in TENSOR_ORDER if k not in weights]
    if missing:
        raise ValueError(f"Missing expected tensors: {missing}")
    return weights


def build_mil_program(w: dict[str, np.ndarray], is_16k: bool):
    flen = 576 if is_16k else 288
    pad_right = 64 if is_16k else 32
    stft_stride = 128 if is_16k else 64
    basis = w["stft.forward_basis_buffer"]
    cutoff = basis.shape[0] // 2
    w_ih_t = w["decoder.rnn.weight_ih"].T.copy()
    w_hh_t = w["decoder.rnn.weight_hh"].T.copy()
    b_rnn = (w["decoder.rnn.bias_ih"] + w["decoder.rnn.bias_hh"]).reshape(1, 512).copy()
    dec_w = w["decoder.decoder.2.weight"].reshape(128, 1).copy()
    dec_b = w["decoder.decoder.2.bias"].reshape(1, 1).copy()

    @mb.program(
        input_specs=[
            mb.TensorSpec(shape=(1, flen)),
            mb.TensorSpec(shape=(2, 1, 128)),
        ],
        opset_version=ct.target.iOS15,
    )
    def prog(audio_input, state_in):
        tail_fwd = mb.slice_by_index(
            x=audio_input, begin=[0, flen - pad_right - 1], end=[1, flen - 1]
        )
        tail = mb.reverse(x=tail_fwd, axes=[1])
        x_pad = mb.concat(values=[audio_input, tail], axis=1)
        x_3d = mb.expand_dims(x=x_pad, axes=[1])

        stft = mb.conv(x=x_3d, weight=basis, strides=[stft_stride], pad_type="valid")
        real = mb.slice_by_index(x=stft, begin=[0, 0, 0], end=[1, cutoff, 4])
        imag = mb.slice_by_index(x=stft, begin=[0, cutoff, 0], end=[1, 2 * cutoff, 4])
        mag = mb.sqrt(x=mb.add(x=mb.mul(x=real, y=real), y=mb.mul(x=imag, y=imag)))

        h = mb.relu(
            x=mb.conv(
                x=mag,
                weight=w["encoder.0.reparam_conv.weight"],
                bias=w["encoder.0.reparam_conv.bias"],
                strides=[1],
                pad_type="custom",
                pad=[1, 1],
            )
        )
        h = mb.relu(
            x=mb.conv(
                x=h,
                weight=w["encoder.1.reparam_conv.weight"],
                bias=w["encoder.1.reparam_conv.bias"],
                strides=[2],
                pad_type="custom",
                pad=[1, 1],
            )
        )
        h = mb.relu(
            x=mb.conv(
                x=h,
                weight=w["encoder.2.reparam_conv.weight"],
                bias=w["encoder.2.reparam_conv.bias"],
                strides=[2],
                pad_type="custom",
                pad=[1, 1],
            )
        )
        h = mb.relu(
            x=mb.conv(
                x=h,
                weight=w["encoder.3.reparam_conv.weight"],
                bias=w["encoder.3.reparam_conv.bias"],
                strides=[1],
                pad_type="custom",
                pad=[1, 1],
            )
        )
        x_rnn = mb.squeeze(x=h, axes=[2])

        h_prev = mb.squeeze(
            x=mb.slice_by_index(x=state_in, begin=[0, 0, 0], end=[1, 1, 128]), axes=[0]
        )
        c_prev = mb.squeeze(
            x=mb.slice_by_index(x=state_in, begin=[1, 0, 0], end=[2, 1, 128]), axes=[0]
        )
        gates = mb.add(
            x=mb.add(x=mb.matmul(x=x_rnn, y=w_ih_t), y=mb.matmul(x=h_prev, y=w_hh_t)),
            y=b_rnn,
        )
        i_g, f_g, g_g, o_g = mb.split(x=gates, num_splits=4, axis=1)
        c_new = mb.add(
            x=mb.mul(x=mb.sigmoid(x=f_g), y=c_prev),
            y=mb.mul(x=mb.sigmoid(x=i_g), y=mb.tanh(x=g_g)),
        )
        h_new = mb.mul(x=mb.sigmoid(x=o_g), y=mb.tanh(x=c_new))

        dec_in = mb.relu(x=h_new)
        logit = mb.add(x=mb.matmul(x=dec_in, y=dec_w), y=dec_b)
        output = mb.sigmoid(x=logit, name="output")
        state_out = mb.stack(values=[h_new, c_new], axis=0, name="state_out")
        return output, state_out

    return prog


def conv1d_np(
    x: np.ndarray, w: np.ndarray, b: np.ndarray | None, stride: int, pad: int
) -> np.ndarray:
    if pad > 0:
        x = np.pad(x, ((0, 0), (pad, pad)), mode="constant")
    c_out, _, k = w.shape
    l_out = (x.shape[1] - k) // stride + 1
    out = np.zeros((c_out, l_out), dtype=np.float32)
    for t in range(l_out):
        seg = x[:, t * stride : t * stride + k]
        out[:, t] = np.tensordot(w, seg, axes=([1, 2], [0, 1]))
    if b is not None:
        out += b[:, None]
    return out


def forward_np(
    x_1d: np.ndarray, state: np.ndarray, w: dict[str, np.ndarray], is_16k: bool
) -> tuple[float, np.ndarray]:
    pad_right = 64 if is_16k else 32
    stride = 128 if is_16k else 64
    x_pad = np.pad(x_1d, (0, pad_right), mode="reflect")[None, :]
    basis = w["stft.forward_basis_buffer"]
    stft_out = conv1d_np(x_pad, basis, None, stride=stride, pad=0)
    cutoff = basis.shape[0] // 2
    real = stft_out[:cutoff]
    imag = stft_out[cutoff:]
    mag = np.sqrt(real * real + imag * imag)

    h_enc = np.maximum(
        0, conv1d_np(mag, w["encoder.0.reparam_conv.weight"], w["encoder.0.reparam_conv.bias"], 1, 1)
    )
    h_enc = np.maximum(
        0, conv1d_np(h_enc, w["encoder.1.reparam_conv.weight"], w["encoder.1.reparam_conv.bias"], 2, 1)
    )
    h_enc = np.maximum(
        0, conv1d_np(h_enc, w["encoder.2.reparam_conv.weight"], w["encoder.2.reparam_conv.bias"], 2, 1)
    )
    h_enc = np.maximum(
        0, conv1d_np(h_enc, w["encoder.3.reparam_conv.weight"], w["encoder.3.reparam_conv.bias"], 1, 1)
    )
    x_rnn = h_enc[:, 0]

    h_prev = state[0, 0]
    c_prev = state[1, 0]
    gates = (
        w["decoder.rnn.weight_ih"] @ x_rnn
        + w["decoder.rnn.bias_ih"]
        + w["decoder.rnn.weight_hh"] @ h_prev
        + w["decoder.rnn.bias_hh"]
    )
    i_g = 1.0 / (1.0 + np.exp(-gates[0:128]))
    f_g = 1.0 / (1.0 + np.exp(-gates[128:256]))
    g_g = np.tanh(gates[256:384])
    o_g = 1.0 / (1.0 + np.exp(-gates[384:512]))
    c_new = f_g * c_prev + i_g * g_g
    h_new = o_g * np.tanh(c_new)

    dec_in = np.maximum(0, h_new)
    logit = float((w["decoder.decoder.2.weight"][0, :, 0] @ dec_in) + w["decoder.decoder.2.bias"][0])
    prob = 1.0 / (1.0 + np.exp(-logit))
    return float(prob), np.stack([h_new[None, :], c_new[None, :]], axis=0).astype(np.float32)


def make_test_frames(sr: int, flen: int) -> list[tuple[str, list[np.ndarray]]]:
    rng = np.random.default_rng(12345 + sr)
    t_total = np.arange(flen * 20, dtype=np.float32) / float(sr)

    zeros = [np.zeros((1, flen), dtype=np.float32) for _ in range(10)]
    tiny = [(rng.standard_normal((1, flen)) * 1e-5).astype(np.float32) for _ in range(10)]
    rand = [(rng.standard_normal((1, flen)) * 0.2).astype(np.float32) for _ in range(30)]

    # Multi-formant speech-like harmonic signal
    f0 = 140.0 if sr == 16000 else 180.0
    sig = (
        0.15 * np.sin(2 * np.pi * f0 * t_total)
        + 0.12 * np.sin(2 * np.pi * 520.0 * t_total)
        + 0.08 * np.sin(2 * np.pi * 1200.0 * t_total)
        + 0.05 * np.sin(2 * np.pi * 2400.0 * t_total)
    ).astype(np.float32)
    env = (0.5 + 0.5 * np.sin(2 * np.pi * 3.0 * t_total)).astype(np.float32)
    sig *= env
    harmonic = [sig[i * flen : (i + 1) * flen].reshape(1, flen) for i in range(20)]

    return [
        ("silence", zeros),
        ("tiny_noise", tiny),
        ("random_0.2", rand),
        ("harmonic", harmonic),
    ]


def verify_coreml(
    mlmodel: ct.models.MLModel,
    sess: ort.InferenceSession,
    sr: int,
    flen: int,
) -> float:
    worst_err = 0.0
    for suite_name, frames in make_test_frames(sr, flen):
        st_ort = np.zeros((2, 1, 128), dtype=np.float32)
        st_cml = np.zeros((2, 1, 128), dtype=np.float32)
        suite_err = 0.0
        for x in frames:
            o_ort, st_ort = sess.run(
                None,
                {"input": x, "state": st_ort, "sr": np.array(sr, dtype=np.int64)},
            )
            res = mlmodel.predict({"audio_input": x, "state_in": st_cml})
            o_cml = np.asarray(res["output"], dtype=np.float32)
            st_cml = np.asarray(res["state_out"], dtype=np.float32)
            if not np.isfinite(o_cml).all() or not np.isfinite(st_cml).all():
                raise RuntimeError(f"Non-finite Core ML output for sr={sr} suite={suite_name}")
            err = abs(float(o_ort[0, 0]) - float(o_cml[0, 0]))
            suite_err = max(suite_err, err)
        worst_err = max(worst_err, suite_err)
        print(f"  CoreML sr={sr} [{suite_name:10s}] max_prob_err={suite_err:.2e}")
    return worst_err


def verify_fp16_weights(
    weights_f16: dict[str, np.ndarray],
    sess: ort.InferenceSession,
    sr: int,
    flen: int,
    is_16k: bool,
) -> float:
    w_f32 = {k: v.astype(np.float32) for k, v in weights_f16.items()}
    worst_err = 0.0
    for suite_name, frames in make_test_frames(sr, flen):
        st_ort = np.zeros((2, 1, 128), dtype=np.float32)
        st_np = np.zeros((2, 1, 128), dtype=np.float32)
        suite_err = 0.0
        for x in frames:
            o_ort, st_ort = sess.run(
                None,
                {"input": x, "state": st_ort, "sr": np.array(sr, dtype=np.int64)},
            )
            o_np, st_np = forward_np(x[0], st_np, w_f32, is_16k)
            if not np.isfinite(o_np) or not np.isfinite(st_np).all():
                raise RuntimeError(f"Non-finite FP16-weight output for sr={sr} suite={suite_name}")
            err = abs(float(o_ort[0, 0]) - float(o_np))
            suite_err = max(suite_err, err)
        worst_err = max(worst_err, suite_err)
        print(f"  FP16bin sr={sr} [{suite_name:10s}] max_prob_err={suite_err:.2e}")
    return worst_err


def dir_size(path: Path) -> int:
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file())


def main() -> int:
    repo_root = Path(__file__).resolve().parent.parent
    onnx_path = repo_root / "ios" / "vad_plus" / "Sources" / "vad_plus" / "Resources" / "silero_vad_v6.onnx"
    if not onnx_path.exists():
        onnx_path = repo_root / "android" / "src" / "main" / "assets" / "silero_vad_v6.onnx"
    if not onnx_path.exists():
        print(f"ERROR: could not find silero_vad_v6.onnx under {repo_root}", file=sys.stderr)
        return 1

    print(f"Loading {onnx_path}...")
    model = onnx.load(str(onnx_path))
    if_node = [n for n in model.graph.node if n.op_type == "If"][0]
    raw_branches = {a.name: extract_branch(a.g) for a in if_node.attribute}
    branch_map = [
        (16000, "16k", True, 576, raw_branches["then_branch"]),
        (8000, "8k", False, 288, raw_branches["else_branch"]),
    ]

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])

    ios_res = repo_root / "ios" / "vad_plus" / "Sources" / "vad_plus" / "Resources"
    macos_res = repo_root / "macos" / "vad_plus" / "Sources" / "vad_plus" / "Resources"
    android_bin = repo_root / "android" / "src" / "main" / "assets" / "silero_vad_v6.bin"

    # 1. Core ML models (.mlmodelc)
    # Use neuralnetwork with FP16-quantized weights: macOS/iOS CoreML mlprogram
    # internally rounds intermediates/ops causing ~3.5e-3 drift vs ORT, whereas
    # neuralnetwork executes FP32 activations with FP16-stored weights (634 KB + 490 KB).
    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        for sr, tag, is_16k, flen, weights in branch_map:
            name = f"silero_vad_v6_{tag}"
            prog = build_mil_program(weights, is_16k)
            mlmodel_f32 = ct.convert(
                prog,
                convert_to="neuralnetwork",
                minimum_deployment_target=ct.target.iOS14,
                compute_units=ct.ComputeUnit.CPU_ONLY,
            )
            mlmodel = ct.models.neural_network.quantization_utils.quantize_weights(
                mlmodel_f32, nbits=16
            )
            pkg = td_path / f"{name}.mlmodel"
            mlmodel.save(str(pkg))
            loaded = ct.models.MLModel(str(pkg), compute_units=ct.ComputeUnit.CPU_ONLY)
            err = verify_coreml(loaded, sess, sr, flen)
            if err >= 3e-3:
                raise RuntimeError(f"{name} FP16-weight CoreML err {err:.2e} >= 3e-3")
            print(f"=> {name}: CoreML neuralnetwork FP16-weights verified (max_prob_err={err:.2e})")

            subprocess.run(
                ["xcrun", "coremlcompiler", "compile", str(pkg), str(td_path)],
                check=True,
                capture_output=True,
            )
            compiled = td_path / f"{name}.mlmodelc"
            if not compiled.exists():
                raise RuntimeError(f"Compiled model not found: {compiled}")
            size_kb = dir_size(compiled) / 1024.0
            print(f"=> {name}.mlmodelc size: {size_kb:.1f} KB")

            for dst_dir in (ios_res, macos_res):
                dst_dir.mkdir(parents=True, exist_ok=True)
                dst = dst_dir / f"{name}.mlmodelc"
                if dst.exists():
                    shutil.rmtree(dst)
                shutil.copytree(compiled, dst)

    # 2. Android compact FP16 binary weights
    android_bin.parent.mkdir(parents=True, exist_ok=True)
    with open(android_bin, "wb") as f:
        f.write(struct.pack("<IIII", MAGIC, VERSION, FLAG_FP16, len(branch_map)))
        for sr, tag, is_16k, flen, weights in branch_map:
            weights_f16 = {k: v.astype("<f2") for k, v in weights.items()}
            err = verify_fp16_weights(weights_f16, sess, sr, flen, is_16k)
            if err >= 3e-3:
                raise RuntimeError(f"FP16 bin sr={sr} err {err:.2e} >= 3e-3")
            print(f"=> Android FP16 bin sr={sr} verified (max_prob_err={err:.2e})")
            f.write(struct.pack("<I", sr))
            for key in TENSOR_ORDER:
                arr = np.ascontiguousarray(weights_f16[key], dtype="<f2")
                f.write(struct.pack("<I", arr.size))
                f.write(arr.tobytes())

    print(f"=> Wrote {android_bin} ({android_bin.stat().st_size / 1024.0:.1f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
