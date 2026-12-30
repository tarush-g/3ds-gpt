"""Export MobileLLM-ParetoQ for the 3DS, adapted from llama2.c/export.py V2."""
import argparse
import json
import struct
from pathlib import Path

import numpy as np
import torch

HEADER = struct.Struct("<10I216x")


def serialize_fp32(file, tensor):
    file.write(tensor.detach().cpu().float().numpy().astype("<f4", copy=False).tobytes())


def serialize_int8(file, tensor):
    file.write(tensor.detach().cpu().numpy().astype(np.int8, copy=False).tobytes())


def quantize_q80(w):
    """Symmetric INT8 with one FP32 scale per embedding row."""
    w = w.float()
    scale = w.abs().amax(dim=1) / 127.0
    if not torch.isfinite(scale).all():
        raise ValueError("Non-finite embedding weights")
    divisor = scale.masked_fill(scale == 0, 1)
    q = (w / divisor[:, None]).round().clamp_(-127, 127).to(torch.int8)
    maxerr = (q.float() * scale[:, None] - w).abs().max().item()
    return q, scale, maxerr


def permute_rope(weight, n_heads):
    """Convert split-half Q/K rows to adjacent real/imaginary pairs."""
    rows, cols = weight.shape
    half = rows // n_heads // 2
    paired = weight.reshape(n_heads, 2, half, cols).transpose(1, 2).reshape(rows, cols).contiguous()
    restored = paired.reshape(n_heads, half, 2, cols).transpose(1, 2).reshape(rows, cols)
    if not torch.equal(restored, weight):
        raise ValueError("RoPE permutation failed to round-trip")
    return paired


def pack_q2(weight):
    if weight.dtype != torch.bfloat16 or weight.ndim != 2 or weight.shape[1] % 4:
        raise ValueError("Expected a BF16 matrix with width divisible by four")
    mag = weight.abs()
    small, large = torch.aminmax(mag, dim=1, keepdim=True)
    outer = mag == large
    valid = (small > 0) & (small < large) & torch.isfinite(large)
    valid &= (outer | (mag == small)).all(dim=1, keepdim=True)
    if not valid.all():
        row = (~valid).nonzero()[0, 0].item()
        raise ValueError(f"Row {row} must have exactly two finite, positive magnitudes")

    # Codes 0..3 mean -large, -small, +small, +large. First weight goes low.
    positive = weight > 0
    q = (positive.byte() << 1) | (positive == outer).byte()
    packed = q[:, 0::4] | (q[:, 1::4] << 2) | (q[:, 2::4] << 4) | (q[:, 3::4] << 6)
    # Preserve the BF16 bits of each (small, large) pair.
    metadata = torch.cat((small, large), dim=1).view(torch.int16)
    return packed, metadata


def unpack_q2(packed, metadata):
    small, large = metadata.view(torch.bfloat16).unbind(dim=1)
    levels = torch.stack((-large, -small, small, large), dim=1)
    shifts = torch.tensor([0, 2, 4, 6], dtype=torch.uint8)
    codes = ((packed.unsqueeze(-1) >> shifts) & 3).flatten(1)
    return levels.gather(1, codes.long())


def load_model(folder):
    with (folder / "config.json").open() as file:
        config = json.load(file)
    expected = dict(model_type="llama", hidden_size=576, intermediate_size=1536,
                    num_hidden_layers=30, num_attention_heads=9, num_key_value_heads=3,
                    head_dim=64, vocab_size=32000, max_position_embeddings=4096,
                    rope_theta=10000.0, rms_norm_eps=1e-5, bos_token_id=1, eos_token_id=2,
                    rope_scaling=None, attention_bias=False, mlp_bias=False, hidden_act="silu")
    for key, value in expected.items():
        if config.get(key) != value:
            raise ValueError(f"Expected {key}={value}, got {config.get(key)}")

    state = torch.load(folder / "pytorch_model.bin", map_location="cpu", weights_only=True)
    state = state.get("state_dict", state)
    dim, hidden = config["hidden_size"], config["intermediate_size"]
    layers, heads = config["num_hidden_layers"], config["num_attention_heads"]
    kv_heads, vocab = config["num_key_value_heads"], config["vocab_size"]
    kv_dim = kv_heads * config["head_dim"]
    params = (dim, hidden, layers, heads, kv_heads, vocab, config["max_position_embeddings"])

    def tensor(name, shape):
        w = state.get(name)
        if w is None or tuple(w.shape) != shape:
            raise ValueError(f"{name}: expected {shape}, got {getattr(w, 'shape', None)}")
        return w

    embedding = tensor("model.embed_tokens.weight", (vocab, dim))
    classifier = tensor("lm_head.weight", (vocab, dim))
    if not torch.equal(embedding, classifier):
        raise ValueError("lm_head and embeddings differ, cannot use shared classifier")
    print(f"Shared classifier: identical values, shared storage: "
          f"{embedding.untyped_storage().data_ptr() == classifier.untyped_storage().data_ptr()}")

    norms = {}
    for kind in ("input_layernorm", "post_attention_layernorm"):
        for i in range(layers):
            name = f"model.layers.{i}.{kind}.weight"
            norms[name] = tensor(name, (dim,))
    norms["model.norm.weight"] = tensor("model.norm.weight", (dim,))

    # V2 order: all layers of each projection before the next projection.
    projections = {}
    for kind, rows, cols, rope_heads in (
        ("self_attn.q", dim, dim, heads),
        ("self_attn.k", kv_dim, dim, kv_heads),
        ("self_attn.v", kv_dim, dim, None),
        ("self_attn.o", dim, dim, None),
        ("mlp.gate", hidden, dim, None),
        ("mlp.down", dim, hidden, None),
        ("mlp.up", hidden, dim, None),
    ):
        for i in range(layers):
            name = f"model.layers.{i}.{kind}_proj.weight"
            w = tensor(name, (rows, cols))
            projections[name] = permute_rope(w, rope_heads) if rope_heads else w
    return params, norms, embedding, projections


def verify_export(path, params, norms, embedding, projections, expected_size):
    if path.stat().st_size != expected_size:
        raise ValueError(f"Expected {expected_size} bytes, found {path.stat().st_size}")
    with path.open("rb") as file:
        offset = 0

        def read(name, size):
            nonlocal offset
            if file.tell() != offset:
                raise ValueError(f"{name}: expected offset {offset}, got {file.tell()}")
            data = file.read(size)
            if len(data) != size:
                raise ValueError(f"{name}: truncated at offset {file.tell()}")
            offset += size
            return data

        header = read("header", 256)
        if struct.unpack_from("<10I", header) != (0x616B3432, 3, *params, 1) or any(header[40:]):
            raise ValueError("Invalid magic, version, model configuration or header padding")
        for name, w in norms.items():
            values = np.frombuffer(read(name, w.numel() * 4), dtype="<f4")
            if not np.array_equal(values, w.float().numpy()):
                raise ValueError(f"{name}: incorrect RMSNorm values")

        q, scales, _ = quantize_q80(embedding)
        if read("embedding", q.numel()) != q.numpy().tobytes():
            raise ValueError("Incorrect embedding INT8 values")
        stored = np.frombuffer(read("scales", scales.numel() * 4), dtype="<f4")
        if not np.array_equal(stored, scales.numpy()):
            raise ValueError("Incorrect embedding scales")

        for name, w in projections.items():
            rows, cols = w.shape
            data = read(name, rows * cols // 4)
            packed = torch.frombuffer(bytearray(data), dtype=torch.uint8).reshape(rows, cols // 4)
            bits = np.frombuffer(read(name, rows * 4), dtype="<i2").astype(np.int16)
            metadata = torch.from_numpy(bits.reshape(rows, 2))
            if not torch.equal(unpack_q2(packed, metadata), w):
                raise ValueError(f"{name}: projection mismatch at end offset {offset}")
        if offset != expected_size or file.read(1):
            raise ValueError(f"Unexpected end of model or trailing data at offset {offset}")


def version3_export(folder, path, verify):
    print(f"Loading {folder}")
    params, norms, embedding, projections = load_model(folder)
    dim, hidden, layers, heads, kv_heads, vocab, seq_len = params
    rows = sum(w.shape[0] for w in projections.values())
    weights = sum(w.numel() for w in projections.values())
    embedding_size = vocab * (dim + 4)
    expected_size = HEADER.size + (2 * layers + 1) * dim * 4 + embedding_size + weights // 4 + rows * 4

    print("Quantizing embeddings")
    q, scales, error = quantize_q80(embedding)
    with path.open("wb") as file:
        file.write(HEADER.pack(0x616B3432, 3, *params, 1))
        for w in norms.values():
            serialize_fp32(file, w)
        serialize_int8(file, q)
        serialize_fp32(file, scales)
        for i, (name, w) in enumerate(projections.items()):
            if i % layers == 0:
                print(f"Packing {name.split('.')[-2]} across {layers} layers")
            try:
                packed, metadata = pack_q2(w)
            except ValueError as exc:
                raise ValueError(f"{name}: {exc}") from exc
            if not torch.equal(unpack_q2(packed, metadata), w):
                raise ValueError(f"{name}: BF16 reconstruction failed")
            # Each matrix has one packed block followed by its own row metadata.
            file.write(packed.numpy().tobytes())
            file.write(metadata.numpy().astype("<i2", copy=False).tobytes())
    if path.stat().st_size != expected_size:
        raise ValueError(f"Incorrect output size, expected {expected_size} bytes")
    if verify:
        print(f"Verifying {path}")
        verify_export(path, params, norms, embedding, projections, expected_size)

    print(f"MobileLLM-ParetoQ: {dim=}, {hidden=}, {layers=}, {heads=}, {kv_heads=}, "
          f"head_dim={dim // heads}, {vocab=}, {seq_len=}")
    print(f"Projections: {len(projections)} matrices, {weights:,} weights, {rows:,} rows")
    print(f"Packed weights: {weights // 4:,} bytes, metadata: {rows * 4:,} bytes")
    print(f"Shared embedding/classifier: {embedding_size:,} bytes including scales")
    print(f"Embedding max absolute error: {error:.9g}, projection reconstruction errors: 0")
    print(f"Wrote {path}: {expected_size:,} bytes ({expected_size / 2**20:.4f} MiB)")
    print("File verification:", "PASS" if verify else "skipped")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="checkpoint directory")
    parser.add_argument("--output", type=Path, required=True, help="output binary")
    parser.add_argument("--verify", action="store_true", help="reopen and verify the binary")
    args = parser.parse_args()
    if args.output.resolve() in ((args.input / name).resolve() for name in ("config.json", "pytorch_model.bin")):
        parser.error("output would overwrite a model input")
    version3_export(args.input, args.output, args.verify)
