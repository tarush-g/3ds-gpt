import torch
import json
from pathlib import Path

MODEL_DIR = Path("models/mobilellm-q2")

print("=== MODEL CONFIGURATION ===")

with open(MODEL_DIR / "config.json") as f:
    config = json.load(f)

print(json.dumps(config, indent=4))

print("\n=== LOADING CHECKPOINT ===")

state = torch.load(
    MODEL_DIR / "pytorch_model.bin",
    map_location="cpu",
    weights_only=True
)

if "state_dict" in state:
    state = state["state_dict"]

total_params = 0
total_bytes = 0
unique_bytes = 0
storages = set()

print("\n=== MODEL TENSORS ===")

for name, tensor in state.items():

    if not isinstance(tensor, torch.Tensor):
        continue

    params = tensor.numel()
    size = params * tensor.element_size()

    total_params += params
    total_bytes += size

    storage = tensor.untyped_storage()
    ptr = storage.data_ptr()

    if ptr not in storages:
        storages.add(ptr)
        unique_bytes += storage.nbytes()

    print(
        f"{name:60s} "
        f"{str(tuple(tensor.shape)):20s} "
        f"{str(tensor.dtype):16s} "
        f"{size / 1048576:.4f} MiB"
    )

print("\n=== QUANTIZATION ANALYSIS ===")

for name, tensor in state.items():

    if not isinstance(tensor, torch.Tensor):
        continue

    if (
        "layers.0." in name
        or "embed_tokens" in name
        or "lm_head" in name
        or "scale" in name.lower()
        or "clip" in name.lower()
    ):

        values = tensor.flatten()[:65536].float()
        unique = torch.unique(values)

        print(f"\n{name}")
        print(f"  Shape: {tuple(tensor.shape)}")
        print(f"  Dtype: {tensor.dtype}")
        print(f"  Sample min: {values.min().item():.8f}")
        print(f"  Sample max: {values.max().item():.8f}")
        print(f"  Sample unique values: {len(unique)}")

        if len(unique) <= 32:
            print(f"  Levels: {unique.tolist()}")

        print(f"  First 8: {values[:8].tolist()}")

print("\n=== EMBEDDING ANALYSIS ===")

embed = state.get("model.embed_tokens.weight")
head = state.get("lm_head.weight")

if embed is not None and head is not None:

    print("Embedding shape:", tuple(embed.shape))
    print("Classifier shape:", tuple(head.shape))

    print(
        "Shared storage:",
        embed.untyped_storage().data_ptr()
        == head.untyped_storage().data_ptr()
    )

    print(
        "Identical values:",
        torch.equal(embed, head)
    )

else:
    print("Embedding present:", embed is not None)
    print("Classifier present:", head is not None)

print("\n=== SUMMARY ===")

print(f"Tensor entries: {len(state)}")
print(f"Logical parameters: {total_params:,}")
print(f"Logical size: {total_bytes / 1048576:.2f} MiB")
print(f"Unique storage: {unique_bytes / 1048576:.2f} MiB")