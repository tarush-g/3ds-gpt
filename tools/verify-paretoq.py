import torch
from pathlib import Path

MODEL_PATH = Path("models/mobilellm-q2/pytorch_model.bin")

state = torch.load(
    MODEL_PATH,
    map_location="cpu",
    weights_only=True
)

if "state_dict" in state:
    state = state["state_dict"]

total_rows = 0
total_weights = 0
total_matrices = 0
invalid_rows = 0
single_magnitude_rows = 0
max_ratio_error = 0.0

for name, tensor in state.items():

    if not name.startswith("model.layers."):
        continue

    if tensor.ndim != 2:
        continue

    if not name.endswith("_proj.weight"):
        continue

    w = tensor.float()

    rows, cols = w.shape

    total_rows += rows
    total_weights += w.numel()
    total_matrices += 1

    # Sort absolute magnitudes within each row
    mags = torch.sort(w.abs(), dim=1).values

    counts = 1 + (
        mags[:, 1:] != mags[:, :-1]
    ).sum(dim=1)

    valid = (counts <= 2) & torch.isfinite(w).all(dim=1)

    invalid = (~valid).sum().item()

    invalid_rows += invalid
    single_magnitude_rows += (counts == 1).sum().item()

    # Check approximate 3:1 ratio
    small = mags[:, 0]
    large = mags[:, -1]

    mask = (counts == 2) & (small > 0)

    if mask.any():
        ratios = large[mask] / small[mask]

        error = torch.abs(ratios - 3.0).max().item()

        max_ratio_error = max(max_ratio_error, error)

    print(
        f"{name:55s} "
        f"Rows: {rows:4d} "
        f"Invalid: {invalid}"
    )

print("\n=== SUMMARY ===")

print(f"Total matrices: {total_matrices}")
print(f"Total rows: {total_rows:,}")
print(f"Total weights: {total_weights:,}")
print(f"Invalid rows: {invalid_rows:,}")
print(f"Single-magnitude rows: {single_magnitude_rows:,}")
print(f"Maximum deviation from 3:1: {max_ratio_error:.8f}")

packed_size = total_weights / 4
metadata_size = total_rows * 4

print(f"Packed weights: {packed_size / 1048576:.4f} MiB")
print(f"Metadata: {metadata_size / 1048576:.4f} MiB")

if (
    invalid_rows == 0
    and total_matrices == 210
    and total_weights == 106168320
):
    print("\nPASS: All projection matrices support 2-bit packing.")
else:
    print("\nFAIL: Investigate checkpoint compatibility.")