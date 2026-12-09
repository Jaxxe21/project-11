"""Settings and image preparation shared by training and the app."""
from PIL import Image, ImageOps

CLASSES = ["healthy", "yellowed", "spotted"]  # order matters; saved with the model
DATA_DIR = "data"  # parent folder that holds the three photo folders
FOLDERS = {  # class name -> folder name inside DATA_DIR (must match exactly)
    "healthy": "Tomato___healthy",
    "yellowed": "Tomato_Yellow",
    "spotted": "Tomato__Spotted",
}
LABELS = {
    "healthy": "Healthy-looking leaf",
    "yellowed": "Predominantly yellowed leaf",
    "spotted": "Leaf with visible spotting",
}
NOTES = {
    "healthy": "The leaf appears mostly green, without major visible yellowing or spotting.",
    "yellowed": "Yellow coloring appears to dominate the visible leaf surface.",
    "spotted": "Visible spots appear to be the main feature of this leaf.",
}
SIZE = 224
MEAN = [0.485, 0.456, 0.406]  # fixed ImageNet values, not fitted on our data
STD = [0.229, 0.224, 0.225]
MODEL_PATH = "leaf_model.pt"


def load_image(path):
    """Open and fully decode an image. Raises ValueError if unusable."""
    if not path:
        raise ValueError("No file selected.")
    try:
        with Image.open(path) as im:
            im = ImageOps.exif_transpose(im)
            im = im.convert("RGB")  # forces a full decode
    except Exception:
        raise ValueError("The file is corrupt or is not a readable image.")
    if min(im.size) < 64:
        raise ValueError("The image is too small (minimum 64 x 64 pixels).")
    return im


def square(im):
    """Pad to a square and resize: no stretching, no cut-off spots, no color changes."""
    return ImageOps.pad(im, (SIZE, SIZE), color=(0, 0, 0))
