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

group_sizes = [4, 8, 16, 32, 64, 128, 192, 256, 576, 1536]

for name, tensor in state.items():

    if "layers.0." not in name:
        continue

    if tensor.ndim != 2:
        continue

    w = tensor.float()

    rows, cols = w.shape

    print("\n" + "=" * 65)
    print(name)
    print(f"Shape: {rows} x {cols}")
    print("=" * 65)

    # Inspect individual rows
    for row in range(min(3, rows)):

        values = torch.unique(w[row])

        print(f"\nRow {row}")
        print(f"Unique values: {len(values)}")

        if len(values) <= 16:
            print(f"Levels: {values.tolist()}")

    print("\nGroup analysis:")

    for gs in group_sizes:

        if cols % gs != 0:
            continue

        groups = w.reshape(-1, gs)

        # Count distinct values in every group
        sorted_values = torch.sort(groups, dim=1).values

        unique_counts = 1 + (
            sorted_values[:, 1:] != sorted_values[:, :-1]
        ).sum(dim=1)

        valid = (unique_counts <= 4).float().mean()

        # Check whether each group contains at most
        # two distinct absolute magnitudes
        abs_values = torch.sort(groups.abs(), dim=1).values

        magnitude_counts = 1 + (
            abs_values[:, 1:] != abs_values[:, :-1]
        ).sum(dim=1)

        two_mag = (magnitude_counts <= 2).float().mean()

        print(
            f"GS={gs:4d} | "
            f"Max unique: {unique_counts.max().item():4d} | "
            f"<=4 levels: {valid.item() * 100:7.3f}% | "
            f"<=2 magnitudes: {two_mag.item() * 100:7.3f}%"
        )