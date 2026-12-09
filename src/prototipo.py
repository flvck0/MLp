"""Prototipo funcional de clasificación automática de hojas de tomate (EFT - TLY1102).

Carga los modelos entrenados de la EP3 (CNN y MLP), aplica exactamente el mismo
preprocesamiento (RGB, 64x64 bilineal, escala [0, 1]), calcula la predicción,
aplica la regla de derivación al agrónomo por baja confianza y genera el mapa
explicativo Grad-CAM para la CNN.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import keras
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from keras import layers
from PIL import Image

SELECTED_CLASSES = [
    "Tomato_healthy",
    "Tomato_Early_blight",
    "Tomato_Late_blight",
    "Tomato_Leaf_Mold",
    "Tomato_Bacterial_spot",
]

CORTO = [c.replace("Tomato_", "") for c in SELECTED_CLASSES]

NOMBRES_ES = {
    "Tomato_healthy": "Sana",
    "Tomato_Early_blight": "Tizón temprano",
    "Tomato_Late_blight": "Tizón tardío",
    "Tomato_Leaf_Mold": "Moho de la hoja",
    "Tomato_Bacterial_spot": "Mancha bacteriana",
}

IMG_SIZE = (64, 64)
DEFAULT_UMBRAL_CONFIANZA = 0.85
ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_MODELS_DIR = ROOT_DIR / "models"


@keras.saving.register_keras_serializable(package="ep3")
class BalanceBlancoAleatorio(layers.Layer):
    """Capa personalizada usada durante la serialización de los modelos EP3."""

    def __init__(self, factor: float = 0.10, seed: int | None = None, **kwargs: Any):
        super().__init__(**kwargs)
        self.factor = factor
        self.seed = seed
        self.generador = keras.random.SeedGenerator(seed)

    def call(self, x, training=None):
        if not training:
            return x
        n = keras.ops.shape(x)[0]
        ganancia = keras.random.uniform(
            (n, 1, 1, 3), 1 - self.factor, 1 + self.factor, seed=self.generador
        )
        return keras.ops.clip(x * ganancia, 0.0, 1.0)

    def get_config(self):
        return {**super().get_config(), "factor": self.factor, "seed": self.seed}


_MODELOS_CACHE: dict[str, keras.Model] = {}


def cargar_modelo(tipo: str = "CNN", models_dir: str | Path = DEFAULT_MODELS_DIR) -> keras.Model:
    """Carga el modelo guardado (`CNN` o `MLP`) reutilizando caché en memoria."""
    tipo_norm = tipo.strip().upper()
    archivo = "cnn_ep3.keras" if tipo_norm == "CNN" else "mlp_ep3.keras"
    ruta = Path(models_dir) / archivo
    clave = str(ruta.resolve())
    if clave not in _MODELOS_CACHE:
        if not ruta.is_file():
            raise FileNotFoundError(f"No se encontró el modelo en: {ruta}")
        _MODELOS_CACHE[clave] = keras.models.load_model(ruta, compile=False)
    return _MODELOS_CACHE[clave]


def preprocesar_imagen(entrada: str | Path | Image.Image | np.ndarray) -> tuple[np.ndarray, Image.Image]:
    """Convierte una imagen de entrada a tensor float32 (64, 64, 3) en [0, 1]."""
    if isinstance(entrada, (str, Path)):
        with Image.open(entrada) as im:
            img_pil = im.convert("RGB")
    elif isinstance(entrada, Image.Image):
        img_pil = entrada.convert("RGB")
    elif isinstance(entrada, np.ndarray):
        arr = entrada
        if arr.dtype != np.uint8:
            arr = np.clip(arr * (255.0 if arr.max() <= 1.0 else 1.0), 0, 255).astype(np.uint8)
        img_pil = Image.fromarray(arr).convert("RGB")
    else:
        raise TypeError(f"Tipo de imagen no soportado: {type(entrada)}")

    resampling = getattr(Image, "Resampling", Image).BILINEAR
    img_64 = img_pil.resize(IMG_SIZE, resampling)
    tensor = np.asarray(img_64, dtype=np.float32) / 255.0
    return tensor, img_pil


def _ultima_capa_conv(modelo: keras.Model) -> str | None:
    candidatas = [
        capa.name
        for capa in modelo.layers
        if capa.name.startswith("relu") and len(capa.output.shape) == 4
    ]
    return candidatas[-1] if candidatas else None


def calcular_gradcam(
    modelo_cnn: keras.Model, img_tensor: np.ndarray, clase_idx: int | None = None
) -> tuple[np.ndarray, int]:
    """Calcula el mapa Grad-CAM 64x64 en [0, 1] sobre los logits de la CNN."""
    capa_conv = _ultima_capa_conv(modelo_cnn)
    if capa_conv is None:
        return np.zeros(IMG_SIZE, dtype=np.float32), int(clase_idx or 0)

    h = tf.convert_to_tensor(img_tensor[None, ...], dtype=tf.float32)
    with tf.GradientTape() as tape:
        conv = None
        for capa in modelo_cnn.layers:
            h = capa(h, training=False)
            if capa.name == capa_conv:
                conv = h
            if capa.name == "logits":
                break
        if clase_idx is None:
            clase_idx = int(tf.argmax(h[0]))
        score = h[:, clase_idx]

    grads = tape.gradient(score, conv)
    pesos = tf.reduce_mean(grads, axis=(0, 1, 2))
    cam = tf.nn.relu(tf.reduce_sum(conv[0] * pesos, axis=-1))
    cam = tf.image.resize(cam[..., None], IMG_SIZE, method="bilinear")[..., 0].numpy()
    cam_norm = cam / (cam.max() + 1e-8)
    return cam_norm.astype(np.float32), int(clase_idx)


def predecir_imagen(
    entrada: str | Path | Image.Image | np.ndarray,
    modelo_cnn: keras.Model | None = None,
    modelo_mlp: keras.Model | None = None,
    umbral_confianza: float = DEFAULT_UMBRAL_CONFIANZA,
    incluir_gradcam: bool = True,
) -> dict[str, Any]:
    """Ejecuta el flujo completo de inferencia para una imagen de hoja de tomate."""
    cnn = modelo_cnn or cargar_modelo("CNN")
    img_tensor, img_pil = preprocesar_imagen(entrada)

    probs = cnn.predict(img_tensor[None, ...], verbose=0)[0]
    idx = int(np.argmax(probs))
    confianza = float(probs[idx])
    clase_tecnica = SELECTED_CLASSES[idx]
    clase_es = NOMBRES_ES[clase_tecnica]

    requiere_revision = confianza < umbral_confianza
    advertencias: list[str] = []
    if requiere_revision:
        advertencias.append(
            f"Confianza ({confianza:.1%}) inferior al umbral operativo ({umbral_confianza:.0%}). "
            "Derivar a revisión humana (agrónomo)."
        )
    if clase_tecnica == "Tomato_Leaf_Mold":
        advertencias.append(
            "Nota de auditoría: en PlantVillage la clase Leaf_Mold presenta sensibilidad al color del fondo; "
            "verificar lesión amarillenta sobre la hoja."
        )
    if clase_tecnica == "Tomato_Early_blight":
        advertencias.append(
            "Nota de auditoría: verificar que no corresponda a Tizón tardío (ambos tizones pueden confundirse a 64x64)."
        )

    recomendacion = (
        "DERIVAR A AGRÓNOMO (baja confianza)"
        if requiere_revision
        else "PREDICCIÓN AUTOMÁTICA ACEPTADA (apoyo al diagnóstico)"
    )

    gradcam_map = None
    if incluir_gradcam:
        gradcam_map, _ = calcular_gradcam(cnn, img_tensor, idx)

    probs_dict = {
        NOMBRES_ES[SELECTED_CLASSES[i]]: float(probs[i])
        for i in np.argsort(-probs)
    }

    resultado: dict[str, Any] = {
        "clase_idx": idx,
        "clase_tecnica": clase_tecnica,
        "clase_corto": CORTO[idx],
        "clase_es": clase_es,
        "confianza": confianza,
        "umbral_confianza": umbral_confianza,
        "requiere_revision_agronomo": requiere_revision,
        "recomendacion": recomendacion,
        "advertencias": advertencias,
        "probabilidades": probs_dict,
        "probs_vector": probs.tolist(),
        "img_preprocesada": img_tensor,
        "img_original": img_pil,
        "gradcam": gradcam_map,
    }

    if modelo_mlp is not None:
        probs_mlp = modelo_mlp.predict(img_tensor[None, ...], verbose=0)[0]
        idx_mlp = int(np.argmax(probs_mlp))
        resultado["mlp"] = {
            "clase_tecnica": SELECTED_CLASSES[idx_mlp],
            "clase_es": NOMBRES_ES[SELECTED_CLASSES[idx_mlp]],
            "confianza": float(probs_mlp[idx_mlp]),
        }

    return resultado


def generar_ficha_prediccion(
    resultado: dict[str, Any],
    titulo_extra: str = "",
    salida_path: str | Path | None = None,
) -> plt.Figure:
    """Genera una ficha visual con imagen 64x64, mapa Grad-CAM y probabilidades."""
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.8), gridspec_kw={"width_ratios": [1, 1, 1.45]})

    axes[0].imshow(resultado["img_preprocesada"])
    axes[0].set_title("Entrada preprocesada (64×64)", fontsize=10)
    axes[0].axis("off")

    axes[1].imshow(resultado["img_preprocesada"])
    if resultado["gradcam"] is not None:
        axes[1].imshow(resultado["gradcam"], cmap="jet", alpha=0.45, vmin=0, vmax=1)
    axes[1].set_title("Mapa Grad-CAM (región activada)", fontsize=10)
    axes[1].axis("off")

    etiquetas = list(resultado["probabilidades"].keys())[::-1]
    valores = list(resultado["probabilidades"].values())[::-1]
    colores = [
        "#d9534f" if (i == len(valores) - 1 and resultado["requiere_revision_agronomo"]) else
        ("#1b7f5c" if i == len(valores) - 1 else "#9aa5b1")
        for i in range(len(valores))
    ]
    bars = axes[2].barh(etiquetas, [v * 100 for v in valores], color=colores)
    axes[2].axvline(resultado["umbral_confianza"] * 100, color="#1f2937", ls="--", lw=1.1, label="Umbral")
    axes[2].set_xlim(0, 108)
    axes[2].set_xlabel("Probabilidad (%)")
    axes[2].set_title(
        f"Predicción: {resultado['clase_es']} ({resultado['confianza']:.1%})",
        fontsize=10,
        fontweight="bold",
    )
    for bar, v in zip(bars, valores):
        axes[2].text(min(v * 100 + 1.5, 95), bar.get_y() + bar.get_height() / 2, f"{v:.1%}", va="center", fontsize=8)

    estado = "DERIVAR A AGRÓNOMO" if resultado["requiere_revision_agronomo"] else "ACEPTADA (apoyo)"
    subtitulo = f"{titulo_extra} | Estado: {estado}" if titulo_extra else f"Estado: {estado}"
    fig.suptitle(subtitulo, fontsize=11, y=1.02)
    plt.tight_layout()
    if salida_path is not None:
        Path(salida_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(salida_path, dpi=150, bbox_inches="tight")
    return fig
