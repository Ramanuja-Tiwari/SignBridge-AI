
import sys
import json
import time
from pathlib import Path

import numpy as np
import torch
import transformers

from numpy.core.multiarray import scalar
from torch.serialization import safe_globals
from transformers.models.bert.modeling_bert import BertLayer


# Compatibility with original INCLUDE repository
transformers.BertLayer = BertLayer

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

sys.path.insert(0, str(INCLUDE_DIR))

from configs import TransformerConfig
from models.transformer import Transformer

from ai.preprocessing.include_preprocessor import (
    IncludePreprocessor
)


class InferenceTransformer(Transformer):

    def forward(self, x):

        x = self.l1(x)

        x = self.embedding(x)

        for layer in self.layers:

            x = layer(x)[0]

        x = torch.max(x, dim=1).values

        # Dropout is disabled during inference
        x = torch.nn.functional.dropout(
            x,
            p=0.2,
            training=self.training
        )

        x = self.l2(x)

        return x


class IncludePredictor:

    def __init__(self, device="cpu"):

        self.device = torch.device(device)

        self.preprocessor = IncludePreprocessor(
            device=device
        )

        self.label_map = self.load_labels()

        self.id_to_label = {
            int(index): label
            for label, index in self.label_map.items()
        }

        self.model = self.load_model()

    def load_labels(self):

        with open(
            LABEL_MAP_PATH,
            "r",
            encoding="utf-8"
        ) as file:

            return json.load(file)

    def load_model(self):

        print("Initializing INCLUDE Transformer...")

        config = TransformerConfig(
            size="small",
            max_position_embeddings=256
        )

        model = InferenceTransformer(
            config=config,
            n_classes=len(self.label_map)
        ).to(self.device)

        allowed_globals = [
            (scalar, "numpy.core.multiarray.scalar"),
            np.dtype,
            np.dtypes.Float64DType,
            np.dtypes.Float32DType
        ]

        with safe_globals(allowed_globals):

            checkpoint = torch.load(
                CHECKPOINT_PATH,
                map_location=self.device,
                weights_only=True
            )

        state_dict = (
            checkpoint["model"]
            if "model" in checkpoint
            else checkpoint
        )

        model.load_state_dict(
            state_dict,
            strict=True
        )

        model.eval()

        print("INCLUDE model loaded successfully")
        print("Device:", self.device)
        print("Classes:", len(self.label_map))

        return model

    def predict(self, landmarks, top_k=5):

        if not 1 <= top_k <= len(self.label_map):

            raise ValueError("Invalid top_k value")

        start_time = time.perf_counter()

        # Convert raw landmarks into model input
        tensor = self.preprocessor.preprocess(
            landmarks
        )

        # Execute pretrained model
        with torch.inference_mode():

            logits = self.model(tensor)

            if not torch.isfinite(logits).all():

                raise RuntimeError(
                    "Model returned invalid scores"
                )

            probabilities = torch.softmax(
                logits,
                dim=1
            )

            scores, indices = torch.topk(
                probabilities,
                k=top_k,
                dim=1
            )

        predictions = []

        for score, index in zip(
            scores[0].tolist(),
            indices[0].tolist()
        ):

            predictions.append({
                "class_id": index,
                "label": self.id_to_label[index],
                "confidence": float(score)
            })

        latency_ms = (
            time.perf_counter() - start_time
        ) * 1000

        return {
            "prediction": predictions[0]["label"],
            "confidence": predictions[0]["confidence"],
            "top_predictions": predictions,
            "latency_ms": round(latency_ms, 2),
            "frames": len(landmarks)
        }
