# Guía de Presentación y Defensa Técnica — EFT (TLY1102)

**Asignatura:** Técnicas Avanzadas de Machine Learning I (`TLY1102`)
**Evaluación:** Evaluación Final Transversal (EFT — 40%)
**Equipo:** Bastián Garrido · José Concha · Benjamín Stagnaro
**Duración máxima:** 10 minutos (evaluación individual con preguntas cruzadas)

---

## Qué cambia respecto a la presentación de la EP3

Tu presentación de la EP3 (12 láminas) ya cubre la mayor parte del contenido técnico. Para cumplir al 100 % con la pauta de la **EFT** solo necesitas aplicar cuatro ajustes:

1. **Actualizar encabezados:** cambiar `EVALUACIÓN PARCIAL N°3` por `EVALUACIÓN FINAL TRANSVERSAL (EFT)` en la portada (lámina 1) y el pie de página.
2. **Incluir explícitamente las 6 fases de CRISP-DM (requisito obligatorio, pág. 6 de la pauta):** en la lámina 4 (*Cómo trabajamos*), mapear los 9 pasos del pipeline a las 6 fases de CRISP-DM (*Comprensión del negocio, Comprensión de los datos, Preparación de los datos, Modelado, Evaluación, Despliegue/Prototipo*).
3. **Incorporar evidencia del prototipo funcional (requisito de situación evaluativa, pág. 1 y 5):** agregar una lámina mostrando el prototipo (`app.py` / `src/prototipo.py`) recibiendo una imagen de entrada, procesándola a `64×64`, entregando la predicción + probabilidades + mapa Grad-CAM y aplicando la regla de derivación al agrónomo cuando la confianza es `< 85 %`.
4. **Hacer visible la trazabilidad EP1 → EP2 → EP3 → EFT:** destacar en la línea de tiempo (lámina 2 y lámina de cierre) por qué se descartaron L2, GAP, *label smoothing* y aumento de color completo con evidencia experimental (63 pruebas + confirmación en 3 semillas).

---

## Estructura sugerida para 10 minutos (13 láminas)

| Bloque / Tiempo | Lámina | Título y ajustes respecto a EP3 | Responsable |
|---|---|---|---|
| **1. Contexto, datos y CRISP-DM** (~3 min 15 s) | **1** | **Portada:** *Detección de enfermedades en hojas de tomate con IA* (cambiar etiqueta a `EFT · TLY1102`). | Bastián Garrido |
| | **2** | **El problema y KPIs:** diagnóstico lento a ojo, variante propia (5 clases, 2.000 imágenes, semilla `1102`, `64×64`, 70/15/15) y evolución `EP1 (82 %) → EP2 (91 %) → EP3/EFT`. | Bastián Garrido |
| | **3** | **Los datos y el hallazgo oculto:** 1.400 / 300 / 300 + 5.350 prueba ampliada; control de calidad (4 pares repetidos, 38 hojas multifoto, 1 fruto etiquetado sano) y el sesgo de sesión/fondo. | Bastián Garrido |
| | **4** | **Metodología CRISP-DM y pipeline de 9 pasos:** mostrar explícitamente las **6 fases de CRISP-DM** sobre el diagrama del pipeline y las 4 reglas de trazabilidad. | Bastián Garrido |
| **2. Modelado, optimización y resultados** (~3 min 30 s) | **5** | **Dos modelos y regularización (MLP vs CNN):** 3,18 M vs 1,14 M parámetros; ablación (Dropout, BatchNorm, aumento, EarlyStopping, L2) y curvas de aprendizaje. | José Concha |
| | **6** | **Optimización y trazabilidad (63 pruebas):** OFAT, Random Search y confirmación con 3 semillas (por qué L2 fue efecto de semilla y GAP/*label smoothing* empeoraron). | José Concha |
| | **7** | **Resultados cuantitativos:** prueba oficial (300) y prueba ampliada (5.350); CNN `90,7 % / 91,4 %` vs MLP `82,3 % / 83,1 %`; matriz de confusión y McNemar (`p ≈ 10⁻⁵⁶`). | José Concha |
| | **8** | **Explicabilidad (Grad-CAM y LIME):** medición cuantitativa del porcentaje de evidencia sobre la hoja (Leaf_Mold solo `10 %` en la hoja). | José Concha |
| **3. Sesgos, prototipo y cierre** (~3 min 15 s) | **9** | **Auditoría de sesgos y robustez:** caída de `−55 pp` en Leaf_Mold con fondo gris neutro; `68 %` de recall en `RS_Late.B`; fragilidad ante ruido y balance de blancos. | Benjamín Stagnaro |
| | **10 (Nueva)** | **Prototipo funcional de inferencia:** flujo `Imagen entrada → 64×64 [0,1] → CNN → Probabilidades + Grad-CAM + Regla de derivación (< 85 %)`. Incluir [`images/eft_evidencia_prototipo.png`](images/eft_evidencia_prototipo.png). | Benjamín Stagnaro |
| | **11** | **Decisión y condiciones de uso:** comparación integral MLP vs CNN (4/7 vs 1/7 KPIs), recomendación como apoyo en laboratorio y derivación humana. | Benjamín Stagnaro |
| | **12** | **Análisis crítico (CRISP-DM Evaluación y Despliegue):** qué funcionó, limitaciones (validación con el mismo sesgo, `64×64`) y mejoras futuras (aleatorizar solo el fondo, *Transfer Learning*). | Benjamín Stagnaro |
| | **13** | **Conclusiones y cierre:** 4 aprendizajes clave + enlace al repositorio `github.com/flvck0/MLp`. | Benjamín Stagnaro |

---

## Respuestas preparadas para las 8 preguntas de defensa (pág. 5 de la pauta)

Como la evaluación es **individual con preguntas cruzadas**, los tres integrantes deben manejar todas las respuestas:

1. **¿Por qué escogieron ese dataset?**
   PlantVillage es un dataset estándar de detección de enfermedades agrícolas (54.000+ imágenes, 38 clases) con alta relevancia productiva. Permite aislar síntomas foliares reales y, al analizarlo a fondo, reveló un problema práctico clave de ciencia de datos: el sesgo de sesión/fondo.

2. **¿Qué variante propia del problema definieron?**
   Clasificación multiclase reducida enfocada en **una sola especie (tomate)** con **5 clases** (`healthy`, `Early_blight`, `Late_blight`, `Leaf_Mold`, `Bacterial_spot`), muestreo balanceado controlado de **400 imágenes por clase** (`2.000` en total), resolución `64×64`, partición estratificada `70/15/15` (`1.400 / 300 / 300`) con semilla fija **`1102`**, más una **prueba ampliada sin fugas de 5.350 imágenes** nuevas. Elegir una sola especie obliga a distinguir enfermedades similares (como los dos tizones) en vez de distinguir especies de plantas.

3. **¿Qué preprocesamiento aplicaron y por qué?**
   Remuestreo bilineal a `64×64×3` (para mantener comparabilidad con el MLP base de la EP1 y controlar el costo de entrada `12.288` vs parámetros), normalización de píxeles a `[0, 1]`, etiquetas en *one-hot* (requerido por `CategoricalCrossentropy` para soportar *label smoothing*) y aumento de datos integrado dentro del modelo (`RandomFlip` horizontal + `RandomRotation ±18°` activo solo en `training=True`).

4. **¿Qué diferencias observaron entre el modelo base (MLP) y el modelo mejorado (CNN)?**
   El MLP aplana la imagen y pierde la vecindad espacial; requiere `3,18 M` de parámetros y llega a un techo de `82,3 %` en prueba oficial (`83,1 %` en ampliada). La CNN preserva la estructura 2D con filtros compartidos, usa un tercio de parámetros (`1,14 M`), alcanza `90,7 %` en oficial (`91,4 %` en ampliada, McNemar `p ≈ 10⁻⁵⁶`), deja pasar 4,5 veces menos hojas enfermas como sanas (`0,49 %` vs `2,21 %`) y permite auditoría espacial con Grad-CAM. A cambio, el MLP es más rápido de entrenar (`76 s` vs `214 s` en CPU) y menos sensible a ruido gaussiano fino.

5. **¿Qué evidencias muestran que el modelo generaliza correctamente (y dónde no)?**
   - *Evidencia positiva:* brecha train–test de `0,072` (bajo el KPI `≤ 0,10`), estabilidad entre 3 semillas (`0,913 ± 0,003` en validación), calibración ECE de `0,022` y desempeño consistente en **5.350 imágenes nunca vistas** (`F1 = 0,914`, `ROC-AUC = 0,994`).
   - *Límite de generalización:* al evaluar por sesión de captura e intervenir el fondo con gris neutro, se comprobó que el modelo usa atajos de fondo en `Leaf_Mold` (`−55 pp` de recall) y cae a `68 %` en `Late_blight` de la sesión `RS_Late.B`.

6. **¿Qué errores cometió el modelo y cómo los interpretan?**
   De 300 imágenes de prueba, la CNN cometió 28 errores; 15 pertenecen a `Late_blight` de la sesión `RS_Late.B` (12 confundidas con `Early_blight`). Ocurre porque ambas comparten el fondo claro de la sesión RS, y a `64×64` las lesiones café son difíciles de separar sin el contexto oscuro del invernadero `GHLB*`.

7. **¿Qué técnica de regularización fue más efectiva?**
   - En el **MLP**, el aumento de datos geométrico (`+10,1 pp` en validación; la brecha pasa de `0,196` a `0,095`) y `BatchNorm` (sin él no logra optimizar).
   - En la **CNN**, la propia arquitectura convolucional ya regulariza (incluso sin regularización llega a `0,897`, aunque memoriza el 100 % del train), siendo **Dropout (`0,4`)** la técnica de mayor impacto (`−1,8 pp` al retirarlo). Además, la confirmación en 3 semillas evitó adoptar `L2 = 0,001`, cuya supuesta mejora (`+1,6 pp`) era ruido de semilla (`+0,4 pp` promedio).

8. **¿Qué cambiarían si tuvieran más tiempo o recursos?**
   (1) Particionar por hoja física y validar con *leave-one-session-out*; (2) segmentar la hoja para aleatorizar **solo el fondo** en el aumento de datos (sin alterar el color de las lesiones); (3) subir la resolución a `128–224 px` usando *Transfer Learning* (MobileNetV2 / EfficientNet-B0) con búsqueda bayesiana (Optuna) en GPU; y (4) validar con fotos reales de campo (ej. *PlantDoc*).
