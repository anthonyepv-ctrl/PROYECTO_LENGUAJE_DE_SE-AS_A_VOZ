import streamlit as st
import cv2
import numpy as np
import time
import os
import sys

# Asegurar importación de módulos locales en 'src'
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.download_model import download_asl_models
from src.recognizer import ASLRecognizer
from src.tts_engine import TextToSpeechManager
from src.translator import ASL_TO_SPANISH

st.set_page_config(
    page_title="Traductor de Lengua de Señas a Voz",
    page_icon="🤟",
    layout="wide"
)

# Estilos CSS limpios y modernos
st.markdown("""
<style>
    .main-title {
        font-size: 2.2rem;
        font-weight: 800;
        color: #1E3A8A;
        text-align: center;
        margin-bottom: 0.2rem;
    }
    .subtitle {
        font-size: 1.05rem;
        color: #4B5563;
        text-align: center;
        margin-bottom: 1.2rem;
    }
    .sentence-box {
        background-color: #EFF6FF;
        border-radius: 12px;
        padding: 18px 22px;
        border: 2px solid #3B82F6;
        min-height: 80px;
        display: flex;
        align-items: center;
        margin-bottom: 15px;
    }
    .sentence-text {
        font-size: 1.7rem;
        font-weight: 700;
        color: #1E40AF;
        word-break: break-word;
    }
    .pred-card {
        background-color: #F8FAFC;
        border-radius: 12px;
        padding: 16px 20px;
        border-left: 6px solid #10B981;
        margin-bottom: 15px;
        box-shadow: 0 1px 4px rgba(0,0,0,0.06);
    }
    .word-active {
        font-size: 2.3rem;
        font-weight: 800;
        color: #047857;
        margin-bottom: 4px;
    }
    .top3-box {
        background-color: #F1F5F9;
        border-radius: 8px;
        padding: 10px 14px;
        font-size: 0.95rem;
        color: #334155;
        margin-top: 8px;
    }
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="main-title">🤟 Traductor de Lenguaje de Señas a Voz y Frases</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Reconocimiento Inteligente de Señas (ASL) a Texto y Voz en Español</div>', unsafe_allow_html=True)

# Descarga automática si no existen los modelos localmente (crucial para Streamlit Cloud)
@st.cache_resource(show_spinner="Descargando pesos y configuración del modelo de Hugging Face...")
def ensure_models_and_load():
    download_asl_models()
    rec = ASLRecognizer(confidence_threshold=0.35)
    tts_mgr = TextToSpeechManager()
    return rec, tts_mgr

recognizer, tts = ensure_models_and_load()

# Configuración lateral
with st.sidebar:
    st.header("⚙️ Configuración del Sistema")
    confidence_thresh = st.slider(
        "Umbral de certeza mínima:",
        min_value=0.20,
        max_value=0.85,
        value=0.35,
        step=0.05,
        help="Ajusta la sensibilidad del modelo ante variaciones sutiles de la mano."
    )
    recognizer.confidence_threshold = confidence_thresh
    
    st.divider()
    st.header("🗣️ Guía de Señas Oficiales (ASL)")
    with st.expander("Ver lista de señas y expresiones", expanded=False):
        st.markdown("""
        - **Hola:** Mano abierta cerca de la sien/frente saludando hacia afuera.
        - **Gracias:** Mano plana saliendo de la barbilla/labios hacia adelante.
        - **Por favor:** Mano plana frotando en círculo sobre el pecho.
        - **Agua:** Letra W (3 dedos) tocando los labios.
        - **Comer:** Yemas de los dedos juntas hacia la boca.
        - **Beber:** Mano en forma de vaso ('C') inclinada a la boca.
        - **Sí:** Puño cerrado asintiendo arriba y abajo.
        - **No:** Índice y medio cerrándose contra el pulgar.
        - **Te quiero:** Gesto I-L-Y (pulgar, índice y meñique estirados).
        - **Libro:** Dos manos juntas abriéndose como las páginas.
        - **Letras dactilológicas:** L, Y, V, W, U, I, D, F, B, C, A, O, K.
        """)

# Inicializar estados de sesión
if "sentence" not in st.session_state:
    st.session_state.sentence = []

if "current_word" not in st.session_state:
    st.session_state.current_word = None

if "current_conf" not in st.session_state:
    st.session_state.current_conf = 0.0

if "audio_to_play" not in st.session_state:
    st.session_state.audio_to_play = None

# Callback para agregar la palabra detectada
def add_current_word():
    word = st.session_state.get("current_word")
    if word:
        st.session_state.sentence.append(word)

# Layout de dos columnas
col_cam, col_info = st.columns([3, 2])

with col_info:
    st.markdown("### 💬 Oración en Construcción")
    
    # Mostrar la oración actual
    sentence_placeholder = st.empty()
    frase_str = " ".join(st.session_state.sentence)
    sentence_placeholder.markdown(f"""
    <div class="sentence-box">
        <div class="sentence-text">{frase_str if frase_str else "<i>(Presiona '➕ Agregar a Oración' para añadir la seña actual)</i>"}</div>
    </div>
    """, unsafe_allow_html=True)
    
    # Botones principales de control de oración
    col_b1, col_b2, col_b3 = st.columns([1.5, 1, 1])
    
    with col_b1:
        btn_add = st.button("➕ Agregar a Oración", use_container_width=True, type="primary")
        if btn_add:
            add_current_word()
            st.rerun()

    with col_b2:
        if st.button("⬅️ Borrar", use_container_width=True):
            if st.session_state.sentence:
                st.session_state.sentence.pop()
                st.rerun()

    with col_b3:
        if st.button("🗑️ Limpiar", use_container_width=True):
            st.session_state.sentence = []
            st.session_state.audio_to_play = None
            st.rerun()

    st.markdown("---")
    
    # Botón para reproducir la oración completa
    col_play, col_audio = st.columns([1.2, 1.8])
    with col_play:
        btn_speak = st.button("🔊 Reproducir Oración", use_container_width=True)
        if btn_speak:
            if st.session_state.sentence:
                oracion_completa = " ".join(st.session_state.sentence)
                # Locución asíncrona local (escritorio)
                tts.speak_async(oracion_completa)
                # Audio para el navegador web (Streamlit Cloud o remoto)
                audio_bytes = tts.generate_audio_bytes(oracion_completa)
                st.session_state.audio_to_play = audio_bytes
            else:
                st.warning("Agrega primero algunas palabras a la oración.")
                
    with col_audio:
        if st.session_state.audio_to_play:
            st.audio(st.session_state.audio_to_play, format="audio/mp3", autoplay=True)

    st.markdown("### 🎯 Seña Detectada en Pantalla")
    current_word_placeholder = st.empty()
    top3_placeholder = st.empty()

with col_cam:
    st.markdown("### 📷 Cámara en Vivo")
    run_camera = st.toggle("Activar Cámara Web", value=False)
    frame_placeholder = st.empty()

if run_camera:
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    
    if not cap.isOpened():
        st.error("No se pudo acceder a la cámara web. Verifica los permisos o asegúrate de que no esté en uso.")
    else:
        # Buffer de estabilización para evitar fluctuaciones accidentales al mover ligeramente un dedo
        history_buffer = []
        stable_word = None
        stable_conf = 0.0
        
        while run_camera:
            ret, frame = cap.read()
            if not ret:
                st.warning("No se recibe señal de video.")
                break
                
            frame = cv2.flip(frame, 1)
            ann_frame, pred_info = recognizer.process_frame(frame)
            
            # Algoritmo de estabilización: requiere que una seña se mantenga consistente
            detected_label = pred_info.get("spanish_label")
            conf_val = pred_info.get("confidence", 0.0)
            
            if detected_label:
                history_buffer.append(detected_label)
                if len(history_buffer) > 6:
                    history_buffer.pop(0)
                # La palabra se vuelve estable si aparece en la mayoría de los últimos fotogramas
                from collections import Counter
                counts = Counter(history_buffer)
                most_common_word, count = counts.most_common(1)[0]
                if count >= 4:
                    stable_word = most_common_word
                    stable_conf = conf_val
            else:
                if len(history_buffer) > 0:
                    history_buffer.pop(0)
                if len(history_buffer) == 0:
                    stable_word = None
                    stable_conf = 0.0

            # Actualizar estado de sesión para el botón
            st.session_state.current_word = stable_word
            st.session_state.current_conf = stable_conf

            # Renderizar video
            frame_rgb = cv2.cvtColor(ann_frame, cv2.COLOR_BGR2RGB)
            frame_placeholder.image(frame_rgb, channels="RGB", use_container_width=True)
            
            # Mostrar tarjeta de seña actual
            if stable_word:
                current_word_placeholder.markdown(f"""
                <div class="pred-card">
                    <div class="word-active">{stable_word}</div>
                    <div>Certeza estabilizada: <b>{stable_conf*100:.1f}%</b></div>
                </div>
                """, unsafe_allow_html=True)
            else:
                if pred_info.get("hands_detected"):
                    current_word_placeholder.info("🖐️ Mano detectada. Mantén la seña firme para fijarla...")
                else:
                    current_word_placeholder.warning("⚠️ Coloca tus manos frente a la cámara.")

            # Mostrar top 3 de apoyo
            top3 = pred_info.get("top3", [])
            if top3:
                top_text = "<b>Candidatos alternativos:</b> " + ", ".join([f"{c['spanish']} ({c['prob']*100:.0f}%)" for c in top3[:3]])
                top3_placeholder.markdown(f"<div class='top3-box'>{top_text}</div>", unsafe_allow_html=True)
            else:
                top3_placeholder.empty()

            # Mantener la oración visible sin recargar todo el script
            frase_act = " ".join(st.session_state.sentence)
            sentence_placeholder.markdown(f"""
            <div class="sentence-box">
                <div class="sentence-text">{frase_act if frase_act else "<i>(Presiona '➕ Agregar a Oración' para añadir la seña actual)</i>"}</div>
            </div>
            """, unsafe_allow_html=True)
            
        cap.release()
else:
    frame_placeholder.info("Activa el interruptor 'Activar Cámara Web' para iniciar la detección.")
    st.session_state.current_word = None
