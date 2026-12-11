"""
Car Model Classifier - Gradio web app

Notebook'ta egittigimiz EfficientNet-B0 modelini yukler ve
kullanicinin yukledigi araba fotografini tahmin eder.

Calistirmak icin (car-classifier klasorunde):
    pip install -r requirements.txt
    python app.py
Sonra tarayicida http://127.0.0.1:7860 adresini ac.
"""
import json
from pathlib import Path

import gradio as gr
import numpy as np
import torch
import torchvision
from torch import nn

BASE_DIR = Path(__file__).parent
MODEL_PATH = BASE_DIR / "models" / "car_effnetb0.pth"
CLASSES_PATH = BASE_DIR / "models" / "class_names.json"

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


# ---------------------------------------------------------------------------
# 1) MODELI YUKLE  (notebook Adim 5 + Adim 8 ile birebir ayni olmali)
# ---------------------------------------------------------------------------

# Sinif isimleri: ImageFolder'in alfabetik sirasi (Adim 8'de kaydettigimiz liste)
class_names = json.loads(CLASSES_PATH.read_text(encoding="utf-8"))

# Ayni mimariyi kur. weights=None -> ImageNet agirliklari indirilmez,
# cunku birazdan kendi egittigimiz agirliklari yukleyecegiz.
weights = torchvision.models.EfficientNet_B0_Weights.DEFAULT
model = torchvision.models.efficientnet_b0(weights=None)

# Classifier'i notebook'taki gibi degistir (1280 -> 196)
model.classifier = nn.Sequential(
    nn.Dropout(p=0.2, inplace=True),
    nn.Linear(in_features=1280, out_features=len(class_names), bias=True),
)

# Kaydettigimiz agirliklari yukle. map_location="cpu": Colab'da GPU'da
# egitildi ama bu bilgisayarda GPU olmayabilir.
model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
model.eval()  # Dropout kapali - tahmin modu

# Test transform'u: egitimdeki auto_transforms'un aynisi
# (resize 256 -> center crop 224 -> tensor -> normalize)
transform = weights.transforms()


# ---------------------------------------------------------------------------
# 2) TAHMIN  (calisma sayfasi Bolum 6'daki duzeltilmis predict fonksiyonu)
# ---------------------------------------------------------------------------

def tensor_to_image(x: torch.Tensor) -> np.ndarray:
    """Normalize edilmis [3, 224, 224] tensoru tekrar gorulebilir resme cevirir.
    Normalize islemini tersine ceviriyoruz: x * std + mean"""
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    img = (x * std + mean).clamp(0, 1)                 # 0-1 araligina geri
    img = img.permute(1, 2, 0).numpy()                 # [3,H,W] -> [H,W,3]
    return (img * 255).astype(np.uint8)


def predict(image):
    if image is None:
        return {}, None

    image = image.convert("RGB")                       # 3 kanal garantisi
    x = transform(image).unsqueeze(0)                  # [1, 3, 224, 224]

    with torch.inference_mode():
        probs = torch.softmax(model(x), dim=1)[0]      # 196 olasilik

    top5 = torch.topk(probs, k=5)
    predictions = {
        class_names[i]: float(p)
        for p, i in zip(top5.values.tolist(), top5.indices.tolist())
    }

    model_view = tensor_to_image(x[0])                 # modelin gordugu resim
    return predictions, model_view


# ---------------------------------------------------------------------------
# 3) ARAYUZ
# ---------------------------------------------------------------------------

with gr.Blocks(title="Car Model Classifier") as demo:
    gr.Markdown(
        """
        # 🚗 Car Model Classifier
        Upload a photo of a car and the model predicts its **make, model and year**
        among 196 classes from the Stanford Cars dataset.
        """
    )

    with gr.Row():
        with gr.Column():
            input_image = gr.Image(type="pil", label="Upload a car photo")
            predict_btn = gr.Button("Predict", variant="primary")

        with gr.Column():
            output_label = gr.Label(num_top_classes=5, label="Top 5 predictions")
            model_view = gr.Image(
                label="What the model sees (after transformation, 224×224)",
                interactive=False,
            )

    gr.Markdown(
        """
        ---
        **Model:** EfficientNet-B0 (transfer learning + fine-tuning of the last 3 blocks)
        · **Test accuracy:** 77.6% · **Dataset:** Stanford Cars (196 classes)

        **Transformation pipeline:** resize 256 → center crop 224 → tensor → ImageNet normalization.
        The image on the right shows the photo after these steps, i.e. exactly what the model receives.

        *Note: the dataset contains cars up to 2012; newer models are not recognized.*
        """
    )

    predict_btn.click(predict, inputs=input_image, outputs=[output_label, model_view])
    input_image.upload(predict, inputs=input_image, outputs=[output_label, model_view])


if __name__ == "__main__":
    demo.launch(theme=gr.themes.Soft())
