"""
Torchvision transform pipelines for CNN training and validation.

Training augmentations are chosen to maximise distribution coverage while
remaining semantically valid for natural image classification:

  - RandomResizedCrop: simulates variable framing and zoom
  - RandomHorizontalFlip: left-right invariance (cats/dogs have no chirality)
  - ColorJitter: lighting and colour robustness
  - RandomErasing: partial occlusion augmentation; forces the model to use
    distributed features rather than single high-contrast patches

These reduce the effective training distribution mismatch (variance) without
introducing label-corrupting transforms (e.g., vertical flip is omitted).

Validation uses only deterministic centre-crop + normalise so metrics are
comparable across runs.
"""

from torchvision import transforms

# ImageNet statistics used as defaults for pre-trained weight compatibility
_MEAN = (0.485, 0.456, 0.406)
_STD = (0.229, 0.224, 0.225)


def build_train_transforms(image_size: int = 64) -> transforms.Compose:
    """
    Return the training augmentation pipeline.

    Args:
        image_size: Target spatial resolution (square) after crop.

    Returns:
        torchvision.transforms.Compose ready for a Dataset.
    """
    return transforms.Compose([
        transforms.RandomResizedCrop(image_size, scale=(0.7, 1.0)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.05),
        transforms.ToTensor(),
        transforms.Normalize(mean=_MEAN, std=_STD),
        transforms.RandomErasing(p=0.2, scale=(0.02, 0.15), ratio=(0.3, 3.3)),
    ])


def build_val_transforms(image_size: int = 64) -> transforms.Compose:
    """
    Return the deterministic validation transform pipeline.

    Args:
        image_size: Target spatial resolution.

    Returns:
        torchvision.transforms.Compose ready for a Dataset.
    """
    return transforms.Compose([
        transforms.Resize(int(image_size * 1.14)),   # slight padding before crop
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=_MEAN, std=_STD),
    ])
