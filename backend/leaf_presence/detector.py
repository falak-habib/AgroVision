"""
Modular binary leaf-presence detector wrapping the trained MobileNetV3-Small model.
Acts as a pre-screening gatekeeper before CropDiseasePredictor without modifying
any original MobileNetV2 disease classification code or artifacts.
"""

import io
import json
from pathlib import Path
from typing import Any, Dict, Optional, Union

from PIL import Image
import torch
import torch.nn as nn
from torchvision import models, transforms

DEFAULT_MODEL_DIR = Path(__file__).resolve().parent / "models" / "mobilenetv3_small"


class LeafPresenceArtifactError(Exception):
    """Raised when leaf-presence model weights or metadata fail to load."""
    pass


class LeafPresenceInferenceError(Exception):
    """Raised when leaf-presence preprocessing or inference fails."""
    pass


class LeafPresenceDetector:
    """
    Loads the trained MobileNetV3-Small binary leaf-presence classifier on CPU
    and predicts LEAF_PRESENT vs NO_LEAF_PRESENT using the exact training
    preprocessing and selected validation threshold (0.25).
    """

    def __init__(
        self,
        model_dir: Optional[Union[str, Path]] = None,
        threshold: Optional[float] = None,
    ):
        self.model_dir = Path(model_dir) if model_dir is not None else DEFAULT_MODEL_DIR
        weights_path = self.model_dir / "model.pt"
        artifact_path = self.model_dir / "artifact.json"

        if not weights_path.exists() or not artifact_path.exists():
            raise LeafPresenceArtifactError(
                "Leaf-presence model artifacts are missing or incomplete."
            )

        try:
            metadata = json.loads(artifact_path.read_text(encoding="utf-8"))
            arch = metadata.get("architecture")
            if arch != "mobilenetv3_small":
                raise LeafPresenceArtifactError(
                    f"Unsupported leaf-presence architecture: {arch}"
                )

            self.class_to_idx: Dict[str, int] = metadata["class_to_idx"]
            self.leaf_index: int = int(self.class_to_idx["LEAF_PRESENT"])
            self.input_size: int = int(metadata.get("input_size", 224))
            norm = metadata.get("normalization", {})
            mean = norm.get("mean", [0.485, 0.456, 0.406])
            std = norm.get("std", [0.229, 0.224, 0.225])
            self.threshold: float = (
                float(threshold)
                if threshold is not None
                else float(metadata.get("selected_threshold", 0.25))
            )

            self.preprocess = transforms.Compose([
                transforms.Resize((self.input_size, self.input_size)),
                transforms.ToTensor(),
                transforms.Normalize(mean=mean, std=std),
            ])

            model = models.mobilenet_v3_small(weights=None)
            in_features = model.classifier[-1].in_features
            model.classifier[-1] = nn.Linear(in_features, 2)
            state_dict = torch.load(weights_path, map_location="cpu", weights_only=True)
            model.load_state_dict(state_dict)
            model.eval()
            self.model = model
        except LeafPresenceArtifactError:
            raise
        except Exception as exc:
            raise LeafPresenceArtifactError(
                f"Failed to load leaf-presence model: {type(exc).__name__}"
            ) from exc

    def _to_rgb_image(self, image_input: Union[Image.Image, bytes, bytearray]) -> Image.Image:
        if isinstance(image_input, Image.Image):
            return image_input if image_input.mode == "RGB" else image_input.convert("RGB")
        if isinstance(image_input, (bytes, bytearray)):
            try:
                with Image.open(io.BytesIO(image_input)) as img:
                    return img.convert("RGB")
            except Exception as exc:
                raise LeafPresenceInferenceError(
                    "Unable to decode uploaded image for leaf detection."
                ) from exc
        raise LeafPresenceInferenceError(
            f"Unsupported image input type: {type(image_input).__name__}"
        )

    @torch.no_grad()
    def predict(self, image_input: Union[Image.Image, bytes, bytearray]) -> Dict[str, Any]:
        """
        Run binary leaf-presence inference on an RGB PIL Image or raw image bytes.
        Returns a structured dictionary with label, is_leaf_present, leaf_probability, and threshold.
        """
        try:
            rgb_img = self._to_rgb_image(image_input)
            tensor = self.preprocess(rgb_img).unsqueeze(0)
            logits = self.model(tensor)
            probs = torch.softmax(logits, dim=1).squeeze(0)
            leaf_prob = float(probs[self.leaf_index].item())
        except LeafPresenceInferenceError:
            raise
        except Exception as exc:
            raise LeafPresenceInferenceError(
                f"Leaf-presence inference failed: {type(exc).__name__}"
            ) from exc

        is_leaf = leaf_prob >= self.threshold
        return {
            "label": "LEAF_PRESENT" if is_leaf else "NO_LEAF_PRESENT",
            "is_leaf_present": is_leaf,
            "leaf_probability": round(leaf_prob, 4),
            "threshold": self.threshold,
        }
