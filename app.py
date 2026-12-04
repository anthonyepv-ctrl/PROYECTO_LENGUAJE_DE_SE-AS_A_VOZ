import streamlit as st
import cv2
import numpy as np
import time
import os
import sys
import threading
import base64
import av
from collections import Counter
from streamlit_webrtc import (
    webrtc_streamer,
    VideoProcessorBase,
    RTCConfiguration,
    WebRtcMode,
    get_hf_ice_servers,
)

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
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="main-title">🤟 Traductor de Lenguaje de Señas a Voz y Frases</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Reconocimiento Inteligente de Señas (ASL) a Texto y Voz en Español</div>', unsafe_allow_html=True)

# Descarga automática si no existen los modelos localmente
@st.cache_resource(show_spinner="Descargando pesos y configuración del modelo de Hugging Face...")
def ensure_models_and_load():
    download_asl_models()
    rec = ASLRecognizer(confidence_threshold=0.35)
    tts_mgr = TextToSpeechManager()
    return rec, tts_mgr

recognizer, tts = ensure_models_and_load()

# Configuración lateral
with st.sidebar:
    st.header("⚙️ Configuración")
    confidence_thresh = st.slider(
        "Umbral de certeza mínima:",
        min_value=0.20,
        max_value=0.85,
        value=0.35,
        step=0.05
    )
    recognizer.confidence_threshold = confidence_thresh
    
    st.divider()
    st.header("🗣️ Guía de Señas (ASL)")
    with st.expander("Ver lista de señas y expresiones", expanded=False):
        st.markdown("""
        - **Hola:** Mano abierta cerca de la sien/frente saludando.
        - **Gracias:** Mano plana saliendo de la barbilla hacia adelante.
        - **Por favor:** Mano plana frotando en círculo sobre el pecho.
        - **Agua:** Letra W (3 dedos) tocando los labios.
        - **Comer:** Yemas de los dedos juntas hacia la boca.
        - **Beber:** Mano en 'C' (vaso) inclinada a la boca.
        - **Sí:** Puño cerrado asintiendo arriba y abajo.
        - **No:** Índice y medio cerrándose contra el pulgar.
        - **Te quiero:** Gesto I-L-Y (pulgar, índice y meñique estirados).
        - **Libro:** Dos manos juntas abriéndose.
        - **Letras:** L, Y, V, W, U, I, D, F, B, C, A, O, K.
        """)

# Inicializar estados de sesión
if "sentence" not in st.session_state:
    st.session_state.sentence = []

if "audio_to_play" not in st.session_state:
    st.session_state.audio_to_play = None

# Servidores STUN públicos y soporte TURN (si se configura HF_TOKEN en Secrets de Streamlit Cloud)
def get_rtc_configuration():
    ice_servers = [
        {"urls": ["stun:stun.l.google.com:19302"]},
        {"urls": ["stun:stun1.l.google.com:19302"]},
        {"urls": ["stun:stun2.l.google.com:19302"]},
        {"urls": ["stun:stun.cloudflare.com:3478"]},
    ]
    hf_token = None
    try:
        hf_token = st.secrets.get("HF_TOKEN")
    except Exception:
        pass
    if not hf_token:
        hf_token = os.environ.get("HF_TOKEN")

    if hf_token:
        try:
            ice_servers = get_hf_ice_servers(token=hf_token) + ice_servers
        except Exception:
            pass

    return RTCConfiguration({"iceServers": ice_servers})


RTC_CONFIGURATION = get_rtc_configuration()

# Lock global para proteger MediaPipe Holistic y PyTorch entre hilos de WebRTC
inference_lock = threading.Lock()

# Procesador de video WebRTC para procesar cada fotograma del navegador del usuario
class VideoProcessor(VideoProcessorBase):
    def __init__(self):
        self.lock = threading.Lock()
        self.detected_word = None
        self.detected_conf = 0.0
        self.history_buffer = []

    def recv(self, frame: av.VideoFrame) -> av.VideoFrame:
        img = frame.to_ndarray(format="bgr24")
        # Espejar para vista natural
        img = cv2.flip(img, 1)

        try:
            # Procesar con el reconocedor de ASL de forma segura entre hilos
            with inference_lock:
                ann_frame, pred_info = recognizer.process_frame(img)
            label = pred_info.get("spanish_label")
            conf = pred_info.get("confidence", 0.0)
        except Exception:
            ann_frame = img
            label = None
            conf = 0.0

        # Filtro de estabilización
        with self.lock:
            if label:
                self.history_buffer.append(label)
                if len(self.history_buffer) > 6:
                    self.history_buffer.pop(0)
                counts = Counter(self.history_buffer)
                most_common, count = counts.most_common(1)[0]
                if count >= 3:
                    self.detected_word = most_common
                    self.detected_conf = conf
            else:
                if len(self.history_buffer) > 0:
                    self.history_buffer.pop(0)
                if len(self.history_buffer) == 0:
                    self.detected_word = None
                    self.detected_conf = 0.0

        # Dibujar cartel sobre el video directamente
        if self.detected_word:
            cv2.rectangle(ann_frame, (10, 10), (420, 65), (0, 0, 0), -1)
            cv2.putText(ann_frame, f"{self.detected_word} ({self.detected_conf*100:.0f}%)", (20, 48),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)

        return av.VideoFrame.from_ndarray(ann_frame, format="bgr24")

# Layout de dos columnas
col_cam, col_info = st.columns([3, 2])

with col_cam:
    st.markdown("### 📷 Cámara Web")
    cam_mode = st.radio(
        "Modo de captura:",
        ["Streaming en Vivo (WebRTC)", "Foto Instantánea (Alternativo si la red bloquea WebRTC)"],
        horizontal=True
    )

    current_stable_word = None
    current_stable_conf = 0.0

    if cam_mode == "Streaming en Vivo (WebRTC)":
        # WebRTC streamer para cámara en el navegador web (funciona en Streamlit Cloud y móvil)
        webrtc_ctx = webrtc_streamer(
            key="asl-translator",
            mode=WebRtcMode.SENDRECV,
            rtc_configuration=RTC_CONFIGURATION,
            video_processor_factory=VideoProcessor,
            media_stream_constraints={
                "video": {"width": {"ideal": 640}, "height": {"ideal": 480}},
                "audio": False,
            },
            async_processing=True
        )
        st.caption("ℹ️ Haz clic en **'START'** y permite el acceso a tu cámara. Si se queda cargando por bloqueo de red, cambia a **'Foto Instantánea'**.")

        if webrtc_ctx and webrtc_ctx.video_processor:
            with webrtc_ctx.video_processor.lock:
                current_stable_word = webrtc_ctx.video_processor.detected_word
                current_stable_conf = webrtc_ctx.video_processor.detected_conf
    else:
        img_file = st.camera_input("Toma una foto realizando la seña")
        if img_file is not None:
            file_bytes = np.asarray(bytearray(img_file.read()), dtype=np.uint8)
            img_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
            if img_bgr is not None:
                img_bgr = cv2.flip(img_bgr, 1)
                with inference_lock:
                    ann_frame, pred_info = recognizer.process_frame(img_bgr)
                current_stable_word = pred_info.get("spanish_label")
                current_stable_conf = pred_info.get("confidence", 0.0)
                st.image(cv2.cvtColor(ann_frame, cv2.COLOR_BGR2RGB), caption="Landmarks detectados", use_container_width=True)

with col_info:
    st.markdown("### 💬 Oración en Construcción")
    
    # Oración actual
    frase_str = " ".join(st.session_state.sentence)
    st.markdown(f"""
    <div class="sentence-box">
        <div class="sentence-text">{frase_str if frase_str else "<i>(Haz una seña y pulsa '➕ Agregar palabra' para formar tu frase)</i>"}</div>
    </div>
    """, unsafe_allow_html=True)
    
    # Botones de control de oración
    col_b1, col_b2, col_b3 = st.columns([1.5, 1, 1])
    
    with col_b1:
        # Botón para añadir la palabra detectada
        btn_add = st.button("➕ Agregar palabra", use_container_width=True, type="primary")
        if btn_add:
            if current_stable_word:
                st.session_state.sentence.append(current_stable_word)
                st.rerun()
            else:
                st.warning("Mantén una seña frente a la cámara antes de presionar Agregar.")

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
    btn_speak = st.button("🔊 Reproducir Oración en Voz Alta", use_container_width=True)
    if btn_speak:
        if st.session_state.sentence:
            oracion_completa = " ".join(st.session_state.sentence)
            # 1. Locución en el sistema local si se corre en escritorio
            tts.speak_async(oracion_completa)
            # 2. Generar audio MP3 para el navegador
            audio_bytes = tts.generate_audio_bytes(oracion_completa)
            st.session_state.audio_to_play = audio_bytes
        else:
            st.warning("Agrega primero algunas palabras a la oración.")
            
    # Reproductor HTML + Audio nativo de Streamlit
    if st.session_state.audio_to_play:
        b64_audio = base64.b64encode(st.session_state.audio_to_play).decode()
        # Inyectar audio HTML con autoplay forzado por Javascript y reproductor visible
        audio_html = f"""
        <audio id="audioPlayer" autoplay controls style="width: 100%; margin-top: 8px;">
            <source src="data:audio/mp3;base64,{b64_audio}" type="audio/mp3">
            Tu navegador no soporta el reproductor de audio.
        </audio>
        <script>
            var player = document.getElementById('audioPlayer');
            if (player) {{
                player.currentTime = 0;
                player.play().catch(function(error) {{
                    console.log("Autoplay bloqueado por políticas del navegador:", error);
                }});
            }}
        </script>
        """
        st.components.v1.html(audio_html, height=65)

    st.markdown("### 🎯 Seña Fijada en Pantalla")
    if current_stable_word:
        st.markdown(f"""
        <div class="pred-card">
            <div class="word-active">{current_stable_word}</div>
            <div>Certeza: <b>{current_stable_conf*100:.1f}%</b></div>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.info("Coloca tu mano y realiza una seña. Aparecerá aquí para agregarla.")
