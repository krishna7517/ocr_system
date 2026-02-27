import torch
from transformers import TrOCRProcessor, VisionEncoderDecoderModel
from PIL import Image
import easyocr
import numpy as np


# -----------------------
# LOAD MODELS FUNCTION
# -----------------------
def load_models():

    # Auto detect GPU
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    MODEL_ID = "k7517/trocr-multidomain-final"

    # Load processor and model from Hugging Face Hub
    processor = TrOCRProcessor.from_pretrained(MODEL_ID)
    model = VisionEncoderDecoderModel.from_pretrained(MODEL_ID)

    model.to(device)
    model.eval()

    # Enable half precision if GPU available (faster)
    if device.type == "cuda":
        model.half()

    # EasyOCR text detection
    reader = easyocr.Reader(['en'], gpu=torch.cuda.is_available())

    return processor, model, reader, device


# -----------------------
# TEXT DETECTION
# -----------------------
def detect_text(image, reader):
    results = reader.readtext(np.array(image), text_threshold=0.6)
    boxes = [bbox for (bbox, text, prob) in results]
    return boxes


# -----------------------
# TEXT RECOGNITION (BATCH)
# -----------------------
def recognize_text(image, boxes, processor, model, device):

    image_np = np.array(image)

    crops = []
    valid_boxes = []

    for bbox in boxes:
        pts = np.array(bbox).astype(int)

        x_min = max(min(pts[:, 0]), 0)
        y_min = max(min(pts[:, 1]), 0)
        x_max = max(pts[:, 0])
        y_max = max(pts[:, 1])

        # Prevent invalid slicing
        if x_max <= x_min or y_max <= y_min:
            continue

        crop = image_np[y_min:y_max, x_min:x_max]

        if crop.shape[0] > 10 and crop.shape[1] > 10:
            crops.append(Image.fromarray(crop).convert("RGB"))
            valid_boxes.append(bbox)

    if len(crops) == 0:
        return []

    with torch.no_grad():

        pixel_values = processor(
            images=crops,
            return_tensors="pt",
            padding=True
        ).pixel_values.to(device)

        # Half precision input if GPU
        if device.type == "cuda":
            pixel_values = pixel_values.half()

        generated_ids = model.generate(
            pixel_values,
            max_length=64,
            num_beams=1
        )

        generated_texts = processor.batch_decode(
            generated_ids,
            skip_special_tokens=True
        )

    return list(zip(valid_boxes, generated_texts))