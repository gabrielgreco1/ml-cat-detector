#!/usr/bin/env python3
"""Web UI for cat detection using YOLO26 + Gradio."""

from pathlib import Path

import gradio as gr
import numpy as np
from PIL import Image
from ultralytics import YOLO

CAT_CLASS_ID = 15
MODEL_PATH = "models/yolo26s-seg.pt"

_model = None


def get_model():
    global _model
    if _model is None:
        _model = YOLO(MODEL_PATH)
    return _model


def detect_cats(image: np.ndarray, conf: float) -> tuple[np.ndarray, str]:
    if image is None:
        return None, "Nenhuma imagem enviada."

    model = get_model()
    # Gradio passes RGB; Ultralytics expects BGR
    bgr = image[:, :, ::-1]
    results = model.predict(bgr, conf=conf, classes=[CAT_CLASS_ID], verbose=False)
    result = results[0]

    annotated = result.plot()  # native Ultralytics rendering (returns BGR)
    annotated_rgb = annotated[:, :, ::-1]  # BGR → RGB for Gradio

    cats = [b for b in result.boxes if int(b.cls) == CAT_CLASS_ID]
    if not cats:
        summary = "Nenhum gato detectado. Tente abaixar o limite de confiança."
    else:
        lines = [f"**{len(cats)} gato(s) detectado(s):**"]
        for i, b in enumerate(cats, 1):
            lines.append(f"- Gato {i}: confiança {float(b.conf):.1%}")
        summary = "\n".join(lines)

    return annotated_rgb, summary


with gr.Blocks(title="Cat Detector", theme=gr.themes.Soft()) as demo:
    gr.Markdown("# Cat Detector - YOLO26 Segmentation")
    gr.Markdown("Envie uma foto e veja a segmentação de gatos em tempo real.")

    with gr.Row():
        with gr.Column():
            input_image = gr.Image(label="Foto do gato", type="numpy")
            conf_slider = gr.Slider(
                minimum=0.05, maximum=0.95, value=0.25, step=0.05,
                label="Confiança mínima",
            )
            detect_btn = gr.Button("Detectar gatos", variant="primary")

        with gr.Column():
            output_image = gr.Image(label="Resultado", type="numpy")
            summary_text = gr.Markdown()

    detect_btn.click(
        fn=detect_cats,
        inputs=[input_image, conf_slider],
        outputs=[output_image, summary_text],
    )

    input_image.change(
        fn=detect_cats,
        inputs=[input_image, conf_slider],
        outputs=[output_image, summary_text],
    )

if __name__ == "__main__":
    print("Carregando modelo YOLO26s...")
    get_model()
    demo.launch(inbrowser=True)
