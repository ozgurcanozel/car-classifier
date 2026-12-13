# 🚗 Car Model Classifier

Fine-grained car recognition (**make, model and year**) on the Stanford Cars dataset (196 classes), built with **transfer learning** on EfficientNet-B0 in PyTorch and served as a **Gradio** web app.

![Web app demo – Bentley Continental GT Coupe 2012](assets/demo_bentley.png)

## Example predictions

| Mercedes-Benz C-Class Sedan 2012 | Bentley Continental GT Coupe 2012 |
| --- | --- |
| ![Mercedes-Benz C-Class prediction](assets/demo_mercedes.png) | ![Bentley Continental GT prediction](assets/demo_bentley.png) |
| Predicted with 100% confidence. | 89% for the 2012 model, 11% for the 2007 model – the model separates two generations of the same car. |

## Results

| Stage | Trainable params | Epochs | Test accuracy |
| --- | --- | --- | --- |
| Classifier head only (frozen backbone) | 251K | 10 | 41.5% |
| + Fine-tuning the last 3 feature blocks | 3.4M | 10 | **77.6%** |
| Baseline: pretrained ViT-Base ([therealcyberlord/stanford-car-vit-patch16](https://huggingface.co/therealcyberlord/stanford-car-vit-patch16)) | ~86M | – | 85.9% |

Both models were evaluated on the same 8,041-image test set. Our EfficientNet-B0 is about 20× smaller than the ViT baseline (17 MB vs. 300+ MB), which makes it much faster in the web app.

> The ViT baseline's author split the original test set into test and validation parts, so part of our test set may have been used for that model's validation. The comparison is approximate.

## Data transformation

The training and test images go through different pipelines:

| | Train | Test / web app |
| --- | --- | --- |
| Resize & crop | `RandomResizedCrop(224)` – random region each epoch | Resize 256 → center crop 224 |
| Flip | `RandomHorizontalFlip()` – a mirrored car is still the same model | – |
| To tensor | `ToTensor()` | `ToTensor()` |
| Normalize | ImageNet mean/std | ImageNet mean/std |

Data augmentation is applied only to the training set; the test set and the web app use the exact preprocessing the pretrained weights expect (`EfficientNet_B0_Weights.DEFAULT.transforms()`).

The web app also shows **what the model actually sees**: the uploaded photo after the test transformation (224×224, de-normalized for display).

## Approach

1. **Data** – Loaded [`tanganke/stanford_cars`](https://huggingface.co/datasets/tanganke/stanford_cars) from Hugging Face and converted it to an `ImageFolder` structure (`train/<class>/`, `test/<class>/`). Class names containing `/` were changed to `-` so they are valid folder names.
2. **Transforms & DataLoaders** – Separate train (augmented) and test transforms, batch size 32.
3. **Model** – EfficientNet-B0 with ImageNet weights. The feature extractor was frozen and the classifier replaced: `Dropout(0.2) → Linear(1280, 196)`.
4. **Training, stage 1** – Only the classifier head, Adam (lr = 1e-3), 10 epochs.
5. **Training, stage 2 (fine-tuning)** – Unfroze the last 3 feature blocks (`model.features[-3:]`), new Adam optimizer with a 10× lower learning rate (1e-4), 10 epochs.
6. **Comparison** – Evaluated a pretrained ViT from Hugging Face on the same test set, using its own image processor and mapping its class order to ours.

Training was done on Google Colab with a GPU. The full workflow is in [`notebooks/stanford_cars_transfer_learning.ipynb`](notebooks/stanford_cars_transfer_learning.ipynb).

## Project structure

```
car-classifier/
├── app.py                  # Gradio web app
├── requirements.txt
├── models/
│   ├── car_effnetb0.pth    # trained weights (state_dict)
│   └── class_names.json    # 196 class names in training order
├── notebooks/
│   └── stanford_cars_transfer_learning.ipynb
└── assets/                 # screenshots for this README
```

## Run locally

```bash
cd car-classifier
pip install -r requirements.txt
python app.py
```

Then open http://127.0.0.1:7860 in your browser and upload a car photo.

![Web app interface](assets/app_interface.png)

## Limitations

- The dataset only contains cars up to 2012, so newer models are not recognized.
- Works best on clear photos with a single car, similar to the Stanford Cars images.
- Many classes differ only by year or body style (e.g. *Audi S4 Sedan 2007* vs. *2012*), which is where most errors happen.

## Acknowledgements

- Stanford Cars dataset: J. Krause, M. Stark, J. Deng, L. Fei-Fei, *3D Object Representations for Fine-Grained Categorization*, 2013.
- [PyTorch / torchvision](https://pytorch.org/), [Gradio](https://www.gradio.app/), [Hugging Face](https://huggingface.co/).
