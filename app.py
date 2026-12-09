"""Prototipo interactivo y CLI para clasificación de hojas de tomate (EFT - TLY1102).

Uso por terminal (CLI):
    python app.py --imagen ruta/a/la/hoja.jpg
    python app.py --imagen ruta/a/la/hoja.jpg --umbral 0.85 --comparar-mlp --guardar-ficha salida.png

Uso como interfaz web (Gradio):
    python app.py --web
    python app.py --web --share   # genera link público temporal (*.gradio.live)
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from src.prototipo import (
    DEFAULT_UMBRAL_CONFIANZA,
    cargar_modelo,
    generar_ficha_prediccion,
    predecir_imagen,
)


def ejecutar_cli(args: argparse.Namespace) -> None:
    cnn = cargar_modelo("CNN")
    mlp = cargar_modelo("MLP") if args.comparar_mlp else None
    res = predecir_imagen(
        args.imagen,
        modelo_cnn=cnn,
        modelo_mlp=mlp,
        umbral_confianza=args.umbral,
        incluir_gradcam=True,
    )

    salida = {
        "imagen": str(args.imagen),
        "clase_predicha": res["clase_es"],
        "clase_tecnica": res["clase_tecnica"],
        "confianza": round(res["confianza"], 4),
        "umbral_confianza": res["umbral_confianza"],
        "requiere_revision_agronomo": res["requiere_revision_agronomo"],
        "recomendacion": res["recomendacion"],
        "probabilidades": {k: round(v, 4) for k, v in res["probabilidades"].items()},
        "advertencias": res["advertencias"],
    }
    if "mlp" in res:
        salida["comparacion_mlp"] = {
            "clase_predicha": res["mlp"]["clase_es"],
            "clase_tecnica": res["mlp"]["clase_tecnica"],
            "confianza": round(res["mlp"]["confianza"], 4),
        }

    print(json.dumps(salida, ensure_ascii=False, indent=2))

    if args.guardar_ficha:
        fig = generar_ficha_prediccion(
            res,
            titulo_extra=Path(args.imagen).name,
            salida_path=args.guardar_ficha,
        )
        plt.close(fig)
        print(f"\nFicha visual guardada en: {args.guardar_ficha}")


def _render_gradcam_overlay(img_original: Image.Image, gradcam: np.ndarray, size: int = 384) -> np.ndarray:
    """Superpone el mapa Grad-CAM (64x64) reescalado sobre la imagen original a mayor resolución."""
    resampling = getattr(Image, "Resampling", Image).BILINEAR
    img_vis = np.asarray(img_original.convert("RGB").resize((size, size), resampling), dtype=np.float32) / 255.0
    cam_pil = Image.fromarray(np.clip(gradcam * 255.0, 0, 255).astype(np.uint8)).resize((size, size), resampling)
    cam_norm = np.asarray(cam_pil, dtype=np.float32) / 255.0

    cmap = plt.get_cmap("jet")
    heatmap = cmap(np.clip(cam_norm, 0.0, 1.0))[..., :3]
    overlay = np.clip(0.55 * img_vis + 0.45 * heatmap, 0.0, 1.0)
    return (overlay * 255).astype(np.uint8)


def lanzar_web(umbral_inicial: float = DEFAULT_UMBRAL_CONFIANZA, share: bool = False) -> None:
    import gradio as gr

    cnn = cargar_modelo("CNN")
    mlp = cargar_modelo("MLP")

    def diagnosticar(imagen, umbral):
        if imagen is None:
            return None, {}, "Sube una imagen de hoja de tomate para diagnosticar."
        res = predecir_imagen(
            imagen,
            modelo_cnn=cnn,
            modelo_mlp=mlp,
            umbral_confianza=float(umbral),
            incluir_gradcam=True,
        )
        overlay = _render_gradcam_overlay(res["img_original"], res["gradcam"])
        mlp_info = res["mlp"]
        estado = "⚠️ **DERIVAR A AGRÓNOMO**" if res["requiere_revision_agronomo"] else "✅ **Predicción aceptada (apoyo)**"
        notas = "\n".join(f"- {a}" for a in res["advertencias"]) if res["advertencias"] else "- Sin advertencias adicionales."
        resumen = (
            f"### {res['clase_es']} (`{res['clase_tecnica']}`)\n"
            f"- **Confianza CNN:** {res['confianza']:.1%}\n"
            f"- **Decisión operativa (umbral {umbral:.0%}):** {estado}\n"
            f"- **Referencia MLP (modelo base):** {mlp_info['clase_es']} ({mlp_info['confianza']:.1%})\n\n"
            f"**Advertencias y contexto de auditoría:**\n{notas}"
        )
        return overlay, res["probabilidades"], resumen

    demo = gr.Interface(
        fn=diagnosticar,
        inputs=[
            gr.Image(type="pil", label="Imagen de hoja de tomate"),
            gr.Slider(0.50, 0.99, value=umbral_inicial, step=0.01, label="Umbral de confianza (derivación)"),
        ],
        outputs=[
            gr.Image(type="numpy", label="Mapa Grad-CAM (región activada por la CNN)", height=320),
            gr.Label(num_top_classes=5, label="Probabilidades por clase (CNN)"),
            gr.Markdown(label="Diagnóstico y recomendación"),
        ],
        title="Prototipo EFT — Clasificación de enfermedades en hojas de tomate (TLY1102)",
        description=(
            "Sistema de apoyo al agrónomo basado en CNN (PlantVillage, 5 clases). "
            "Uso recomendado bajo condiciones controladas de hoja aislada sobre fondo uniforme."
        ),
        flagging_mode="never",
    )
    demo.launch(share=share)


def main() -> None:
    parser = argparse.ArgumentParser(description="Prototipo de clasificación de hojas de tomate (EFT - TLY1102)")
    parser.add_argument("--imagen", type=str, help="Ruta a una imagen de entrada (.jpg/.png)")
    parser.add_argument("--umbral", type=float, default=DEFAULT_UMBRAL_CONFIANZA, help="Umbral de confianza para derivar")
    parser.add_argument("--comparar-mlp", action="store_true", help="Incluir predicción del modelo base MLP")
    parser.add_argument("--guardar-ficha", type=str, help="Ruta para guardar la ficha visual con Grad-CAM")
    parser.add_argument("--web", action="store_true", help="Iniciar interfaz web interactiva con Gradio")
    parser.add_argument("--share", action="store_true", help="Generar enlace público temporal de Gradio (útil en Colab)")
    args = parser.parse_args()

    if args.web or args.share:
        lanzar_web(args.umbral, share=args.share)
    elif args.imagen:
        ejecutar_cli(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
