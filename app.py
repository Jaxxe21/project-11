"""Gradio app: preview, validate, predict, review, history (F1-F6)."""
from pathlib import Path

import gradio as gr
import torch
from torchvision.transforms import functional as TF

from common import LABELS, MEAN, MODEL_PATH, NOTES, STD, load_image, square
from train import build_model

if not Path(MODEL_PATH).exists():
    raise SystemExit("No trained model found. Run: python train.py")
saved = torch.load(MODEL_PATH, weights_only=True)
CLASSES = saved["classes"]
MODEL = build_model(pretrained=False)
MODEL.load_state_dict(saved["state"])
MODEL.eval()


def crop(im, left, right, top, bottom):
    w, h = im.size
    return im.crop((int(w * left / 100), int(h * top / 100),
                    int(w * (1 - right / 100)), int(h * (1 - bottom / 100))))


def preview(path, left, right, top, bottom):
    """F1/F2: validate the file and show what the model will see."""
    if not path:
        return None, "Upload one close-up photo of a tomato leaf."
    try:
        im = crop(load_image(path), left, right, top, bottom)
    except ValueError as e:
        return None, f"ERROR: {e} Press Retry and choose another file."
    return im, "Valid image. Press Classify, or Manual Review if it is out of scope."


def record(history, path, label, status):
    return history + [[len(history) + 1, Path(path).name if path else "(none)", label, status]]


def classify(path, left, right, top, bottom, history):
    """F3/F4: real inference with the saved model."""
    try:
        im = crop(load_image(path), left, right, top, bottom)
    except ValueError as e:
        history = record(history, path, "-", "Error")
        return f"### Error\n{e} Press Retry.", history, history
    x = TF.normalize(TF.to_tensor(square(im)), MEAN, STD).unsqueeze(0)
    with torch.no_grad():
        name = CLASSES[MODEL(x).argmax(1).item()]
    history = record(history, path, LABELS[name], "Predicted")
    text = (f"### {LABELS[name]}\n{NOTES[name]}\n\n"
            "*This describes visible appearance only. It is not a diagnosis.*")
    return text, history, history


def review(path, history):
    """F5: user-chosen review for readable but out-of-scope photos."""
    if not path:
        return "Upload a photo first.", history, history
    try:
        load_image(path)
    except ValueError as e:
        return f"### Error\n{e} Press Retry.", history, history
    history = record(history, path, "-", "Manual Review")
    return "### Marked for Manual Review\nNo category was assigned.", history, history


with gr.Blocks(title="Leaf Appearance Recognition") as demo:
    gr.Markdown("# Plant Leaf Condition Recognition\nOne close-up tomato leaf per photo. "
                "Use **Manual Review** for other species, several leaves or mixed appearance.")
    history = gr.State([])
    with gr.Row():
        with gr.Column():
            file = gr.File(label="Leaf photo", type="filepath")  # lets us check corrupt files
            with gr.Accordion("Crop (percent to trim)", open=False):
                sliders = [gr.Slider(0, 45, 0, step=1, label=n)
                           for n in ["Left", "Right", "Top", "Bottom"]]
        with gr.Column():
            image = gr.Image(label="Preview", interactive=False)
            status = gr.Textbox(label="Status", interactive=False)
    with gr.Row():
        go = gr.Button("Classify", variant="primary")
        manual = gr.Button("Manual Review")
        retry = gr.Button("Retry")
    result = gr.Markdown()
    table = gr.Dataframe(headers=["#", "Input", "Label", "Status"], label="Session history",
                         interactive=False)
    clear = gr.Button("Clear History")

    inputs = [file, *sliders]
    # A new file or crop removes the old result, so nothing stale is shown.
    file.change(preview, inputs, [image, status]).then(lambda: "", None, result)
    for s in sliders:
        s.release(preview, inputs, [image, status]).then(lambda: "", None, result)
    go.click(classify, [*inputs, history], [result, history, table])
    manual.click(review, [file, history], [result, history, table])
    retry.click(lambda: (None, None, "", "", 0, 0, 0, 0), None,
                [file, image, status, result, *sliders])
    clear.click(lambda: ([], [], ""), None, [history, table, result])

if __name__ == "__main__":
    demo.launch(share=True,server_name="0.0.0.0")