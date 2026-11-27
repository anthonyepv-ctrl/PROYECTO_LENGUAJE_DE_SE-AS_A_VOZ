# Sistema de Traducción de Lengua de Señas (ASL) a Texto y Voz en Español

Aplicación web interactiva desarrollada con **Streamlit**, **MediaPipe** y **PyTorch** para la traducción en tiempo real de American Sign Language (ASL) a texto y voz en idioma español, con soporte para construcción y reproducción de oraciones completas.

---

## 🌟 Características Principales
1. **Reconocimiento Inteligente Híbrido:**
   - **Palabras y expresiones de uso frecuente:** *Hola, Gracias, Por favor, Agua, Comer, Beber, Sí, No, Ayuda, Te quiero, Libro*.
   - **Abecedario dactilológico:** Reconocimiento articular de letras (*A, B, C, D, F, I, K, L, O, U, V, W, Y*).
   - **Red Neuronal Profunda:** Arquitectura híbrida CNN 1D + Bi-LSTM + Mecanismo de Atención preentrenada sobre 77 clases de ASL.
2. **Estabilización de Gestos:**
   - Algoritmo de persistencia temporal que evita que la palabra cambie erráticamente ante pequeños movimientos de la mano o los dedos.
3. **Construcción Manual de Frases:**
   - Botón **"➕ Agregar a Oración"**: Añade la palabra fijada en pantalla solo cuando el usuario lo desea.
   - Botón **"🔊 Reproducir Oración"**: Sintetiza y lee toda la frase acumulada de corrido en español.
   - Botones de edición: **"⬅️ Borrar"** (última palabra) y **"🗑️ Limpiar"** (oración completa).
4. **Despliegue Multiplataforma (Streamlit Cloud):**
   - Configurado con descarga automática de pesos desde Hugging Face (`namratha2412/asl-improved-recognition`).
   - Soporte de audio en navegador con `gTTS` y audio local en escritorio con `pyttsx3`.

---

## 📁 Estructura del Repositorio

```text
├── .streamlit/
│   └── config.toml           # Configuración de tema y servidor web
├── models/
│   ├── label_encoder_classes.npy # Mapeo de las 77 clases
│   ├── model_config.json     # Metadatos del modelo
│   └── training_history.png  # Gráfica de entrenamiento y curvas de pérdida
├── src/
│   ├── download_model.py     # Descarga automática de pesos desde Hugging Face
│   ├── model.py              # Definición de red neuronal (PyTorch)
│   ├── landmark_extractor.py # Extracción articular y pose con MediaPipe Holistic
│   ├── geometric_classifier.py # Clasificador geométrico de letras dactilológicas
│   ├── word_classifier.py    # Clasificador cinemático de palabras en ASL
│   ├── recognizer.py         # Orquestador del pipeline en tiempo real
│   ├── translator.py         # Mapeo léxico Inglés -> Español
│   └── tts_engine.py         # Motor de síntesis de voz (pyttsx3 + gTTS)
├── app.py                    # Aplicación Web principal en Streamlit
├── app_desktop.py            # Versión de escritorio ligera en OpenCV
├── packages.txt              # Dependencias del sistema operativo (Linux / Streamlit Cloud)
├── requirements.txt          # Dependencias de Python
├── ejecutar.bat              # Lanzador en 1 clic para Windows
└── .gitignore                # Reglas de exclusión para Git
```

---

## 🚀 Ejecución Local

### 1. Requisitos
- Python 3.10 o 3.11 instalado.
- Cámara web funcional.

### 2. Instalación de Dependencias
```bash
pip install -r requirements.txt
```

### 3. Iniciar la Aplicación Web
```bash
streamlit run app.py
```

O en Windows ejecutando directamente:
```cmd
ejecutar.bat
```

---

## ☁️ Despliegue en Streamlit Cloud (Online 24/7)

Para mantener el proyecto desplegado y accesible públicamente durante semanas:
1. Sube este repositorio a tu cuenta de **GitHub**.
2. Ingresa a [share.streamlit.io](https://share.streamlit.io/) e inicia sesión con tu GitHub.
3. Haz clic en **"New app"**:
   - **Repository:** `tu-usuario/tu-repositorio`
   - **Branch:** `main`
   - **Main file path:** `app.py`
4. Presiona **"Deploy!"**. Streamlit Cloud instalará automáticamente los paquetes de `requirements.txt` y `packages.txt`, descargará los pesos de Hugging Face y generará tu enlace público permanente `https://tu-proyecto.streamlit.app`.
