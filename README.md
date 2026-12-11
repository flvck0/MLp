# Evaluación Final Transversal (EFT) — Clasificación de Enfermedades en Hojas de Tomate: MLP vs CNN

**Asignatura:** TLY1102 — Técnicas Avanzadas de Machine Learning I  
**Evaluación:** Evaluación Final Transversal (EFT — 40 %)  
**Equipo:** Bastián Garrido · José Concha · Benjamín Stagnaro  
**Notebook principal EFT:** [`notebooks/plantvillage_eft.ipynb`](notebooks/plantvillage_eft.ipynb)  
**Prototipo funcional:** [`app.py`](app.py) y [`src/prototipo.py`](src/prototipo.py)  
**Entregas anteriores:** EP1 ([`informe_tecnico.md`](informe_tecnico.md)), EP2 ([`informe_ep2.md`](informe_ep2.md)) y EP3 ([`informe_ep3.md`](informe_ep3.md))

---

## Resumen ejecutivo

Este proyecto integra el trabajo desarrollado en **EP1, EP2 y EP3** dentro de un pipeline reproducible bajo metodología **CRISP-DM**, junto con un **prototipo funcional de clasificación automática** capaz de recibir imágenes de hojas de tomate, procesarlas, entregar una predicción de clase con probabilidades, mostrar su mapa explicativo **Grad-CAM** y aplicar una regla de derivación al agrónomo cuando la confianza es inferior al **85 %**.

| Modelo | Accuracy (oficial, 300 img.) | F1 macro (oficial) | F1 macro (ampliada, 5.350 img.) | Enfermas → sana (ampliada) | Parámetros |
|---|---|---|---|---|---|
| MLP base (EP1) | 82,33 % | 81,92 % | 82,30 % | 2,26 % | 3.181.061 |
| CNN base (EP2) | 91,00 % | 91,05 % | 91,91 % | 0,66 % | 1.143.493 |
| MLP optimizado (EP3/EFT) | 82,33 % | 82,15 % | 83,07 % | 2,21 % | 3.181.061 |
| **CNN optimizada (EP3/EFT)** | **90,67 %** | **90,67 %** | **91,44 %** | **0,49 %** | **1.143.493** |

La CNN supera al MLP de forma estadísticamente significativa (McNemar `p = 0,0001` en la prueba oficial y `p ≈ 10⁻⁵⁶` en la prueba ampliada), usando un tercio de los parámetros.

---

## 1. Descripción del problema de negocio

El tomate es un cultivo de alto valor y alta exposición a enfermedades foliares. Hoy el diagnóstico depende de la inspección visual de un agrónomo: es lento, costoso de escalar y dependiente de la experiencia individual. Una detección tardía de enfermedades agresivas como el *tizón tardío* puede comprometer un cultivo completo en pocos días.

**Solución propuesta:** dado el registro fotográfico de una hoja de tomate, clasificarla automáticamente en una de cinco categorías (una sana y cuatro patologías) para priorizar la revisión en terreno y dirigir tratamientos solo a los sectores afectados:

| Clase técnica | Nombre común | Tipo | Señal visual principal |
|---|---|---|---|
| `Tomato_healthy` | Sana | Control | Hoja verde uniforme, sin lesiones |
| `Tomato_Early_blight` | Tizón temprano | Hongo | Manchas café con anillos concéntricos |
| `Tomato_Late_blight` | Tizón tardío | Hongo | Lesiones irregulares café oscuro con halo pálido |
| `Tomato_Leaf_Mold` | Moho de la hoja | Hongo | Manchas amarillentas difusas en el haz |
| `Tomato_Bacterial_spot` | Mancha bacteriana | Bacteria | Puntos pequeños, oscuros y numerosos |

### Variante propia del grupo

Para garantizar autenticidad, trazabilidad y comparación justa entre arquitecturas, definimos una variante controlada del problema desde la EP1 y la mantuvimos intacta hasta la EFT:

- **Selección de una sola especie y 5 clases:** obliga a distinguir síntomas entre enfermedades de tomate (incluyendo dos tizones visualmente similares) en lugar de distinguir especies de plantas.
- **Reducción controlada balanceada:** **400 imágenes por clase** (`2.000` en total) muestreadas al azar.
- **Semilla fija única:** `1102` en muestreo, partición e inicialización.
- **Partición estratificada fija:** `70 / 15 / 15` (`1.400` entrenamiento, `300` validación, `300` prueba oficial), almacenada en `models/particion_*.csv` como fuente única de verdad.
- **Resolución uniforme:** `64 × 64 × 3` píxeles (escalado a `[0, 1]`).
- **Prueba ampliada sin fugas:** auditoría adicional sobre **5.350 imágenes** restantes de las cinco clases, excluyendo duplicados exactos, fotos de hojas ya presentes en la muestra y etiquetas sospechosas (`models/particion_ampliada_ep3.csv`).

---

## 2. Objetivos del proyecto

**Objetivo general:** construir, optimizar, auditar y desplegar como prototipo funcional un sistema de clasificación automática de enfermedades en hojas de tomate comparando un Perceptrón Multicapa (MLP) y una Red Neuronal Convolucional (CNN), justificando técnicamente cada decisión bajo CRISP-DM.

**Objetivos específicos:**
1. Preparar y auditar el subconjunto de PlantVillage documentando calidad, particiones, semilla y sesgos de captura.
2. Implementar y comparar dos arquitecturas (MLP base vs CNN mejorada) en un pipeline modular idéntico.
3. Medir mediante ablación el aporte de cada técnica de regularización (Dropout, BatchNorm, aumento de datos, EarlyStopping, L2).
4. Optimizar hiperparámetros con experimentos controlados (OFAT, Random Search y confirmación multi-semilla).
5. Evaluar desempeño, calibración, explicabilidad (Grad-CAM y LIME), robustez y sesgos por origen.
6. Entregar un prototipo funcional capaz de recibir imágenes nuevas, explicar su predicción y derivar casos de baja confianza al agrónomo.

---

## 3. Definición de KPIs

Definidos antes del entrenamiento para responder tanto a precisión técnica como a riesgo agrícola (costo asimétrico de dejar pasar una planta enferma como sana):

| KPI | Meta | Resultado MLP | Resultado CNN | ¿Cumple CNN? |
|---|---|---|---|---|
| F1 macro (prueba oficial, 300 img.) | ≥ 0,91 | 0,821 | 0,907 | No (a 1 imagen) |
| F1 macro (prueba ampliada, 5.350 img.) | ≥ 0,90 | 0,831 | **0,914** | **Sí** |
| Recall de clases enfermas (prueba oficial) | ≥ 0,90 | 0,779 | 0,883 (0,921 ampliada) | No |
| Enfermas clasificadas como sanas (ampliada) | ≤ 1,0 % | 2,21 % | **0,49 %** | **Sí** |
| Brecha de generalización (train − prueba) | ≤ 0,10 | 0,155 | **0,072** | **Sí** |
| Estabilidad entre semillas (desv. F1 val) | ≤ 0,02 | 0,017 | **0,003** | **Sí** |
| Diferencia de recall entre sesiones de captura | ≤ 0,15 | 0,38 | 0,30 | No (sesgo detectado) |

---

## 4. Fuentes de datos utilizadas

Se utiliza el dataset **PlantVillage** de Kaggle ([`emmarex/plantdisease`](https://www.kaggle.com/datasets/emmarex/plantdisease)), compuesto por fotografías RGB de `256 × 256` tomadas en condiciones controladas sobre fondo uniforme. Las 5 carpetas de tomate seleccionadas reúnen **7.579 imágenes**:

| Subconjunto | Cantidad | Propósito |
|---|---|---|
| Entrenamiento | 1.400 (280/clase) | Ajuste de pesos |
| Validación | 300 (60/clase) | EarlyStopping, ablación, OFAT, Random Search y selección |
| Prueba oficial | 300 (60/clase) | Evaluación final comparable entre EP1, EP2 y EP3 |
| Prueba ampliada | 5.350 (sin fugas) | Auditoría estadística de error, calibración y subgrupos |
| Muestras de demostración (`samples/`) | 5 (1/clase) | Ejecución inmediata del prototipo sin descargar todo el dataset |

---

## 5. Preparación y análisis exploratorio de los datos (EDA)

### Hallazgos de calidad
- Sin archivos corruptos; todas las imágenes originales son RGB `256 × 256`.
- **4 pares de duplicados exactos (MD5)** dentro de entrenamiento.
- **38 hojas fotografiadas múltiples veces** (`Leaf N Day D`): 7 imágenes de prueba tienen otra toma de la misma hoja en entrenamiento. Al construir la prueba ampliada se excluyeron `220` fotos de hojas ya presentes en la muestra.
- **Etiquetas dudosas:** 1 fotografía de fruto de tomate etiquetada como `Tomato_healthy` en entrenamiento y 2 hojas sin lesiones en `Late_blight` fuera de la muestra.

### Sesgo principal descubierto: clase confundida con sesión de captura
Los prefijos de los archivos revelan la sesión de laboratorio donde se capturó cada foto (`RS_Erly.B`, `GHLB2`, `Crnl_L.Mold`, `GCREC_Bact.Sp`, `UF.GRC_BS_Lab`). Ninguna sesión aparece en dos clases, y cada sesión tiene su propio fondo e iluminación (por ejemplo, el fondo de `Leaf_Mold` es el más azulado).

![Origen y color de fondo](images/ep3_02_origen_fondo.png)

### Preprocesamiento
- Redimensionamiento bilineal a `64 × 64 × 3` y normalización a `[0, 1]`.
- Codificación de etiquetas en *one-hot* (requerida para evaluar *label smoothing*).
- Aumento de datos integrado como capas del modelo (activas solo con `training=True`): espejo horizontal y rotación `±18°` (`geom`), más variantes experimentales `geom+color` (con capa propia `BalanceBlancoAleatorio`) y `geom+color+zoom`.

---

## 6. Metodología utilizada (CRISP-DM)

| Fase CRISP-DM | Qué se ejecutó | Dónde se evidencia |
|---|---|---|
| **1. Comprensión del negocio** | Problema agrícola, objetivos, 7 KPIs y análisis de costo asimétrico de errores. | Sección 1 del notebook y este README |
| **2. Comprensión de los datos** | Inventario de `7.579` imágenes, duplicados MD5, hojas repetidas, etiquetas dudosas y análisis de sesiones. | Sección 4.2 del notebook |
| **3. Preparación de los datos** | Partición fija `70/15/15`, prueba ampliada sin fugas (`5.350`), tensores `64×64` `[0, 1]` y aumento de datos. | Secciones 4.1 y 4.3 del notebook |
| **4. Modelado** | MLP base vs CNN, ablación de regularización, OFAT, Random Search y confirmación multi-semilla (`63` pruebas). | Secciones 5, 6 y 7 del notebook |
| **5. Evaluación** | Métricas en prueba oficial y ampliada, McNemar, ECE, Grad-CAM, LIME, sesgo por sesión y robustez. | Secciones 8, 9, 10 y 11 del notebook |
| **6. Despliegue (Prototipo)** | Prototipo funcional de inferencia (`app.py`, `src/prototipo.py`), regla de derivación (`< 85 %`) y Grad-CAM en vivo. | Sección 14 del notebook y `app.py` |

---

## 7. Desarrollo de los modelos (MLP vs CNN)

Ambos modelos comparten exactamente la misma interfaz (`construir_modelo()`), preprocesamiento, tamaño de lote (`32`), optimizador (`Adam`, `lr = 0,001`), tope de `60` épocas, `EarlyStopping` (paciencia `8`) y `ReduceLROnPlateau` (paciencia `4`), con la capa de salida separada en `logits` + `Softmax` para habilitar Grad-CAM sin saturación:

- **MLP base:** `aumento → Flatten (12.288) → [Dense(256) → BN → ReLU → Dropout(0,3)] → [Dense(128) → BN → ReLU → Dropout(0,3)] → Dense(5)` (`3.181.061` parámetros, `L2 = 1e-4`).
- **CNN mejorada:** `aumento → [Conv2D(32) → BN → ReLU → MaxPool] → [Conv2D(64) → BN → ReLU → MaxPool] → [Conv2D(128) → BN → ReLU → MaxPool] → Flatten → Dense(128) → Dropout(0,4) → Dense(5)` (`1.143.493` parámetros).

---

## 8. Regularización y optimización de hiperparámetros

### Ablación de regularización (quitar una técnica a la vez)
- **MLP:** la regularización aporta **+9,7 pp** de F1 en validación (`0,882` vs `0,785` sin regularización; brecha sube de `0,095` a `0,164`). El aumento de datos es decisivo (`−10,1 pp` al quitarlo) y sin `BatchNorm` la red no converge (`0,370`).
- **CNN:** la arquitectura convolucional ya regulariza (`0,897` sin regularización frente a `0,910` base, aunque memoriza el `100 %` del entrenamiento). La técnica individual de mayor impacto es **Dropout (`0,4`)** (`−1,8 pp` al retirarlo).

### Búsqueda de hiperparámetros (63 experimentos en caché `models/ep3_experimentos/`)
1. **OFAT (un cambio a la vez):** probar `lr` (`0,0005 / 0,002`), `batch_size` (`16 / 64`), `dropout`, `L2`, neuronas densas (`64 / 256`), cabeza `GlobalAveragePooling` (`−4,6 pp` por *underfitting*), `label_smoothing = 0,1` (empeora calibración ECE de `0,041` a `0,107`) y `geom+color` (`−4 pp` en validación). Solo `L2 = 0,001` en la CNN superó el umbral de `+1 pp` (`+1,6 pp` en 1 semilla).
2. **Random Search:** 14 combinaciones aleatorias (`6` CNN, `8` MLP); ninguna superó a la base y reveló colapsos por interacción (`Dropout 0,6 + lote 16 + 64 neuronas` cayó a `F1 = 0,11`).
3. **Confirmación con 3 semillas (`1102, 1103, 1104`):** la ventaja de `L2 = 0,001` casi desapareció (`0,917 ± 0,008` vs `0,913 ± 0,003` base). Por la regla preestablecida (empate `< 1 pp` → menor brecha), se confirmó la **configuración base** de la CNN (`brecha 0,055`) y del MLP (`0,868 ± 0,017`).

---

## 9. Evaluación de resultados, auditoría y prototipo funcional

### Desempeño cuantitativo y matriz de confusión
- En la prueba oficial (`300` imágenes), la CNN obtiene `90,67 %` de accuracy/F1 (28 errores, 15 concentrados en `Late_blight` de la sesión `RS_Late.B`, 12 de ellos confundidos con `Early_blight`).
- En la prueba ampliada (`5.350` imágenes), la CNN alcanza `92,6 %` de accuracy (`F1 = 0,914`, `ROC-AUC = 0,994`) y solo deja pasar el **0,49 %** (`21 de 4.249`) de hojas enfermas como sanas.

![Comparación en prueba oficial](images/ep3_08_comparacion_prueba.png)
![Matriz de confusión CNN](images/ep3_08_cnn_matriz_confusion.png)

### Explicabilidad, sesgos y robustez
- **Grad-CAM cuantitativo:** solo el **10 %** de la activación de `Leaf_Mold` cae sobre la hoja (el resto mira el fondo azulado); en `Bacterial_spot` el **72 %** se concentra sobre los puntos de la hoja.
- **LIME (MLP vs CNN):** confirma que el atajo de fondo viene del dataset (`23 %` en hoja en MLP y `29 %` en CNN para `Leaf_Mold`).
- **Prueba causal (fondo gris neutro):** al reemplazar solo el fondo por gris neutro, el recall de `Leaf_Mold` cae **−55 pp** en la CNN y el F1 global baja `−30 pp`.
- **Brecha entre sesiones:** en `Late_blight`, la CNN logra `98 %` en invernadero (`GHLB*`), pero cae a **68 %** en la sesión `RS_Late.B` (`Δ = 0,30`).
- **Robustez:** ante perturbaciones (brillo, ruido gaussiano `σ = 0,05`, desenfoque, tinte frío), la CNN cae `31 pp` en promedio frente a `16 pp` del MLP.

### Prototipo funcional e inferencia con derivación (`app.py` / `src/prototipo.py`)

El prototipo encapsula la inferencia de punta a punta para imágenes individuales nuevas:
1. Preprocesa la imagen de entrada a `64 × 64` RGB en `[0, 1]`.
2. Ejecuta la **CNN** (y opcionalmente el **MLP** como referencia) y calcula el mapa **Grad-CAM**.
3. Aplica un **umbral operativo de confianza de `0,85`** calibrado sobre `models/predicciones_test_ep3.csv`: automatiza el **84,0 %** de los casos con **95,63 % de acierto** y deriva el **16,0 %** restante al agrónomo, atrapando el **60,7 % de los errores (`17/28`)**.

![Regla de derivación por confianza](images/eft_derivacion_umbral.png)
![Evidencia de funcionamiento del prototipo](images/eft_evidencia_prototipo.png)

---

## 10. Conclusiones, limitaciones y recomendaciones

- **Conclusiones:** La CNN es superior al MLP en precisión, detección de enfermas, generalización, estabilidad entre semillas, calibración y explicabilidad. Sin embargo, el hallazgo más valioso estuvo en los datos: las métricas globales ocultaban un sesgo de sesión que compromete el desempeño cuando cambia el fondo o la iluminación.
- **Limitaciones:** validación con el mismo sesgo de sesión que el entrenamiento; partición original por imagen y no por hoja; resolución fija `64 × 64` que dificulta separar los dos tizones en la misma sesión; ausencia de fotos reales de campo.
- **Recomendaciones para el negocio:** usar la CNN **únicamente como apoyo al agrónomo en condiciones controladas** (hoja aislada y fondo uniforme), manteniendo **derivación humana** cuando la confianza sea `< 85 %`. Para llevarla a campo en una siguiente versión: (1) segmentar la hoja y aleatorizar **solo el fondo** al entrenar, (2) validar con *leave-one-session-out*, y (3) escalar a `128–224 px` con *Transfer Learning* (MobileNetV2 / EfficientNet-B0) y fotos reales de campo (ej. *PlantDoc*).

---

## 11. Anexo de Trazabilidad (EP1 → EP2 → EP3 → EFT)

| Etapa | Decisión / Hipótesis | Evidencia observada | Cambio aplicado / Resultado |
|---|---|---|---|
| **EP1** | Variante de 5 clases de tomate (`400/clase`), semilla `1102`, `64×64`, `70/15/15` y MLP base `256 → 128`. | Accuracy `82,33 %`, F1 `81,92 %`, brecha `0,148`, `3,18 M` parámetros. | Se congelan las particiones `models/particion_*.csv` y se concluye techo arquitectónico por `Flatten`. |
| **EP2** | CNN de 3 bloques (`32 → 64 → 128`) bajo idénticas particiones y protocolo. | Accuracy `91,00 %`, F1 `91,05 %`, McNemar `p = 0,0002`, `1,14 M` parámetros. | La CNN reemplaza al MLP; Grad-CAM revela dependencia del fondo en `Leaf_Mold`. |
| **EP3 (EDA)** | Auditoría de MD5, IDs de hoja y prefijos de sesión en `7.579` imágenes. | `4` duplicados en train, `38` hojas multifoto, `1` fruto como sano, sesgo total clase–sesión. | Se crea prueba ampliada sin fugas (`5.350` img.) y KPI de sesgo entre orígenes (`≤ 0,15`). |
| **EP3 (Ablación)** | Retirar una técnica de regularización a la vez en MLP y CNN. | MLP cae `−9,7 pp` sin regularización (`−51 pp` sin BN); CNN cae `−1,3 pp` (Dropout `−1,8 pp`). | Se conservan `Dropout 0,4` (CNN) y esquema completo (MLP). |
| **EP3 (63 pruebas)** | OFAT + Random Search sobre `lr`, lote, `dropout`, `L2`, neuronas, `GAP`, `label_smoothing`, `geom+color`. | `GAP` (`−4,6 pp`), `lr=0,002` (`−12,1 pp`), `label_smoothing` (ECE `0,107`), `geom+color` (`−4 pp`), `L2=0,001` (`+1,6 pp` en 1 semilla). | Se descartan ajustes inferiores y solo `L2=0,001` pasa a confirmación multi-semilla. |
| **EP3 (3 semillas)** | Confirmar candidatas con semillas `1102, 1103, 1104`. | CNN Base `0,913 ± 0,003` (brecha `0,055`) vs `L2=0,001` `0,917 ± 0,008` (brecha `0,061`). | Se confirma configuración base por menor brecha y estabilidad, evitando mejora falsa por semilla. |
| **EP3 (Auditoría)** | Subgrupos por sesión, intervención con fondo gris neutro y perturbaciones. | `−55 pp` recall en `Leaf_Mold` con fondo neutro; `68 %` recall en `RS_Late.B`; `−31 pp` caída media ante perturbaciones. | Se restringe recomendación a laboratorio y se definen mitigaciones futuras. |
| **EFT (Prototipo)** | Implementar módulo de inferencia (`src/prototipo.py`, `app.py`), umbral `0,85`, notebook EFT y CRISP-DM. | Umbral `0,85` automatiza `84 %` (`95,63 %` acierto); `5/5` muestras demo correctas en CNN vs `4/5` en MLP. | Entrega consolidada con evidencia visual (`images/eft_*.png`) y guía de defensa. |

---

## 12. Estructura del proyecto y cómo ejecutarlo

```text
MLp/
├── README.md                        documentación técnica principal EFT
├── requirements.txt                 dependencias reproducibles del proyecto
├── app.py                           prototipo CLI e interfaz web Gradio
├── presentacion_eft.pptx            presentación EFT (13 láminas, incluye CRISP-DM y prototipo)
├── src/
│   └── prototipo.py                 carga de modelos, preprocesamiento, inferencia y Grad-CAM
├── notebooks/
│   ├── plantvillage_eft.ipynb       notebook principal EFT (pipeline + prototipo + trazabilidad)
│   ├── plantvillage_ep3.ipynb       notebook histórico EP3
│   ├── plantvillage_cnn.ipynb       notebook histórico EP2
│   └── plantvillage_mlp.ipynb       notebook histórico EP1
├── samples/                         5 imágenes de muestra (1 por clase) para probar el prototipo al instante
├── data/                            dataset PlantVillage completo (excluido de Git por tamaño; ver abajo)
├── models/                          modelos .keras, particiones .csv, métricas y caché ep3_experimentos/
├── images/                          figuras EP1 (0*), EP2 (cnn_*), EP3 (ep3_*) y EFT (eft_*)
├── informe_tecnico.md               informe histórico EP1
├── informe_ep2.md                   informe histórico EP2
└── informe_ep3.md                   informe histórico EP3
```
### Como ver el prototipo en web facil y rapido con google colab

!git clone https://github.com/flvck0/MLp.git

!pip install -q gradio

%cd MLp

!python app.py --web --share

### Cómo probar el prototipo en terminal funcional de inmediato (sin descargar todo el dataset)

1. Instala las dependencias:
   ```bash
   pip install -r requirements.txt
   ```
2. Clasifica una imagen por terminal (generando predicción, comparación MLP y ficha Grad-CAM):
   ```bash
   python app.py --imagen samples/Tomato_Early_blight.jpg --comparar-mlp --guardar-ficha ficha_ejemplo.png
   ```
3. O inicia la interfaz web interactiva en el navegador:
   ```bash
   python app.py --web
   ```

### Cómo reproducir el entrenamiento y auditoría completa (`notebooks/plantvillage_eft.ipynb`)

- **En local:** descarga [PlantVillage](https://www.kaggle.com/datasets/emmarex/plantdisease) y deja el zip en `data/raw/PlantVillage.zip` o las carpetas de clases en `data/PlantVillage/<clase>/*.jpg`. Luego ejecuta `notebooks/plantvillage_eft.ipynb`.
- **En Google Colab:** sube `PlantVillage.zip` al panel de archivos de la sesión y ejecuta todas las celdas de `notebooks/plantvillage_eft.ipynb` (con `REUTILIZAR_RESULTADOS = True` usa la caché de `models/ep3_experimentos/` y corre en pocos minutos con GPU T4).
