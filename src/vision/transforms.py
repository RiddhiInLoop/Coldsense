"""
Image Preprocessing and Augmentation Pipeline for Produce Ripeness Recognition.
"""

import json
from pathlib import Path
from typing import Dict, Any
from torchvision import transforms

# Standard ImageNet normalization parameters
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
DEFAULT_IMAGE_SIZE = (224, 224)


def get_transforms(split: str = "train", img_size: int = 224):
    """
    Returns torchvision transforms for training, validation, or inference.
    
    Training augmentations preserve physiological color signals:
    - Moderate rotation and flips simulate camera angles in storage racks.
    - Minimal hue jitter (<= 0.02) to prevent altering biological chlorophyll/carotenoid progression.
    """
    if split == "train":
        return transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=15),
            transforms.ColorJitter(
                brightness=0.12,
                contrast=0.12,
                saturation=0.12,
                hue=0.02  # Crucial: tight bound on hue to preserve ripeness color semantics
            ),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])
    else:
        # Validation / Test / Production Inference: Deterministic preprocessing
        return transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])


def get_preprocessing_metadata(img_size: int = 224) -> Dict[str, Any]:
    """Returns a dictionary containing all preprocessing hyperparameters."""
    return {
        "model_architecture": "mobilenet_v3_small",
        "input_color_space": "RGB",
        "target_image_size": [img_size, img_size],
        "normalization": {
            "mean": IMAGENET_MEAN,
            "std": IMAGENET_STD,
            "rescaling": "1/255.0"
        },
        "train_augmentations": {
            "random_horizontal_flip_p": 0.5,
            "random_rotation_degrees": 15,
            "color_jitter": {
                "brightness": 0.12,
                "contrast": 0.12,
                "saturation": 0.12,
                "hue_max_delta": 0.02
            }
        },
        "inference_transforms": [
            f"Resize({img_size}, {img_size})",
            "ToTensor()",
            f"Normalize(mean={IMAGENET_MEAN}, std={IMAGENET_STD})"
        ]
    }


def save_preprocessing_config(output_path: str, img_size: int = 224):
    """Serializes the preprocessing configuration to a JSON file."""
    metadata = get_preprocessing_metadata(img_size)
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
    print(f"[Preprocessing] Configuration saved to: {output_path}")
