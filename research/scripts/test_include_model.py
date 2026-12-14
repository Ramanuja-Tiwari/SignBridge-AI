
import sys
import json
from pathlib import Path

import torch
import numpy as np
import transformers

from numpy.core.multiarray import scalar
from torch.serialization import safe_globals
from transformers.models.bert.modeling_bert import BertLayer


# ----------------------------------------
# 1. Compatibility with original INCLUDE
# ----------------------------------------

transformers.BertLayer = BertLayer


# ----------------------------------------
# 2. Project paths
# ----------------------------------------

ROOT = Path(__file__).resolve().parents[2]

INCLUDE_DIR = ROOT / "research" / "INCLUDE"

CHECKPOINT_PATH = (
    ROOT
    / "research"
    / "checkpoints"
    / "include_no_cnn_transformer_small.pth"
)

LABEL_MAP_PATH = (
    INCLUDE_DIR
    / "label_maps"
    / "label_map_include.json"
)

# Make the external INCLUDE repository importable
sys.path.insert(0, str(INCLUDE_DIR))

from configs import TransformerConfig
from models.transformer import Transformer


# ----------------------------------------
# 3. Main function
# ----------------------------------------

def main():

    # Select device
    device = torch.device("cpu")

    print("Device:", device)

    # Verify required files
    if not CHECKPOINT_PATH.is_file():
        raise FileNotFoundError(CHECKPOINT_PATH)

    if not LABEL_MAP_PATH.is_file():
        raise FileNotFoundError(LABEL_MAP_PATH)

    # Load label mapping
    with open(LABEL_MAP_PATH, "r", encoding="utf-8") as file:
        label_map = json.load(file)

    print("Number of classes:", len(label_map))

    # Initialize model configuration
    config = TransformerConfig(
        size="small",
        max_position_embeddings=256
    )

    # Initialize model architecture
    model = Transformer(
        config=config,
        n_classes=len(label_map)
    ).to(device)

    print("Model architecture initialized")

    # ----------------------------------------
    # 4. Load pretrained checkpoint
    # ----------------------------------------

    print("Loading checkpoint with NumPy compatibility...")

    allowed_globals = [
        (scalar, "numpy.core.multiarray.scalar"),
        np.dtype,
        np.dtypes.Float64DType,
        np.dtypes.Float32DType
    ]

    with safe_globals(allowed_globals):
        checkpoint = torch.load(
            CHECKPOINT_PATH,
            map_location=device,
            weights_only=True
        )

    print("Checkpoint loaded successfully")
    print("Checkpoint keys:", list(checkpoint.keys()))

    # Extract pretrained model weights
    if "model" in checkpoint:
        state_dict = checkpoint["model"]
    else:
        state_dict = checkpoint

    # Verify architecture compatibility
    model.load_state_dict(
        state_dict,
        strict=True
    )

    print("Pretrained weights loaded successfully")

    # Set evaluation mode
    model.eval()

    # ----------------------------------------
    # 5. Synthetic inference test
    # ----------------------------------------

    dummy_input = torch.zeros(
        (1, 169, 134),
        dtype=torch.float32,
        device=device
    )

    print("Input shape:", dummy_input.shape)

    with torch.inference_mode():
        output = model(dummy_input)

    print("Output shape:", output.shape)

    assert output.shape == (1, len(label_map))
    assert torch.isfinite(output).all()

    print("All output values are finite")

    # Calculate model parameters
    total_params = sum(
        p.numel() for p in model.parameters()
    )

    print("Total parameters:", f"{total_params:,}")

    print("\nMODEL SMOKE TEST PASSED")


# ----------------------------------------
# 6. Entry point
# ----------------------------------------

if __name__ == "__main__":
    main()
