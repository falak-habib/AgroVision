"""
Consistent image preprocessing and moderate data augmentation for Batch 3.3.
Both MobileNetV3-Small and EfficientNet-B0 use identical 224x224 RGB ImageNet normalization
for controlled architectural comparison.
"""

from torchvision import transforms

INPUT_SIZE = 224
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def get_train_transforms(input_size: int = INPUT_SIZE) -> transforms.Compose:
    """Moderate, leaf-preserving augmentations for training."""
    return transforms.Compose([
        transforms.RandomResizedCrop(input_size, scale=(0.75, 1.0), ratio=(0.85, 1.15)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.2),
        transforms.RandomRotation(degrees=20),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.04),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def get_eval_transforms(input_size: int = INPUT_SIZE) -> transforms.Compose:
    """Deterministic preprocessing for validation, test, and CPU inference."""
    return transforms.Compose([
        transforms.Resize((input_size, input_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
