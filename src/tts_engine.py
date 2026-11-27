import os
import threading
import tempfile
import io
import pyttsx3
from gtts import gTTS

class TextToSpeechManager:
    """
    Gestor de síntesis de voz en español.
    Soporta:
    1. pyttsx3 (reproducción por altavoz local, funciona en Windows/Linux de escritorio).
    2. gTTS en memoria (genera bytes MP3 reproducibles directamente en el navegador por st.audio,
       imprescindible cuando la app se despliega en Streamlit Cloud o en un servidor remoto).
    """
    def __init__(self):
        self._engine = None

    def speak_async(self, text: str):
        """Reproduce la voz de manera asíncrona local mediante pyttsx3."""
        def _run():
            try:
                engine = pyttsx3.init()
                voices = engine.getProperty('voices')
                for v in voices:
                    if "spanish" in v.name.lower() or "helena" in v.name.lower() or "sabina" in v.name.lower():
                        engine.setProperty('voice', v.id)
                        break
                engine.setProperty('rate', 150)
                engine.say(text)
                engine.runAndWait()
            except Exception as ex:
                # En servidores cloud sin dispositivo de audio de escritorio (Streamlit Cloud), pyttsx3 puede no sonar
                pass

        thread = threading.Thread(target=_run, daemon=True)
        thread.start()

    def generate_audio_bytes(self, text: str) -> bytes:
        """
        Genera el audio en bytes (MP3) en memoria utilizando gTTS en español.
        Permite que cualquier usuario en la web o en móvil escuche la frase en su propio navegador.
        """
        if not text or not text.strip():
            return None
        try:
            buf = io.BytesIO()
            tts = gTTS(text=text.strip(), lang='es', slow=False)
            tts.write_to_fp(buf)
            buf.seek(0)
            return buf.read()
        except Exception as e:
            print(f"[!] Error generando audio con gTTS: {e}")
            return None
