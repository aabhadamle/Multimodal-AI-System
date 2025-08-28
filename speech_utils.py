import io
import tempfile
import speech_recognition as sr
from streamlit_mic_recorder import mic_recorder
from pydub import AudioSegment
import streamlit as st

def transcribe_audio_bytes(audio_bytes: bytes, mime_type: str) -> str:
    recognizer = sr.Recognizer()

    try:
        # Save to temp file with correct extension
        ext = mime_type.split("/")[-1] if mime_type else "wav"
        with tempfile.NamedTemporaryFile(delete=False, suffix=f".{ext}") as tmp_in:
            tmp_in.write(audio_bytes)
            tmp_in.flush()
            input_path = tmp_in.name

        # Convert to WAV using ffmpeg via pydub
        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp_out:
            try:
                sound = AudioSegment.from_file(input_path, format=ext)
            except Exception:
                # If format detection fails, try raw WAV
                sound = AudioSegment.from_file(input_path)

            sound.export(tmp_out.name, format="wav")
            wav_path = tmp_out.name

        # Now pass the WAV file to speech_recognition
        with sr.AudioFile(wav_path) as source:
            audio_data = recognizer.record(source)

        return recognizer.recognize_google(audio_data)

    except sr.UnknownValueError:
        return "❌ Could not understand the audio."
    except sr.RequestError:
        return "❌ Could not connect to Google Speech Recognition API."
    except Exception as e:
        return f"⚠️ Audio processing error: {e}"


def record_audio():
    """
    Record audio using streamlit-mic-recorder widget.
    Returns a dict with keys 'bytes' and 'mime_type' if audio is recorded.
    """

    audio = mic_recorder(
        start_prompt="🎙️",
        stop_prompt="⏹️",
        just_once=True,
        use_container_width=True
    )
    return audio


def process_voice_command(audio_data: dict) -> dict:
    """
    Process a recorded voice command, returning transcription and intent.
    """
    if not audio_data or "bytes" not in audio_data:
        return {"error": "No audio data", "text": None, "intent": None}

    transcription = transcribe_audio_bytes(audio_data["bytes"], audio_data.get("mime_type", "audio/wav"))

    if transcription.startswith(("❌", "⚠️")):
        return {"error": transcription, "text": None, "intent": None}

    # Simple intent detection
    intent = "general_chat"
    if any(word in transcription.lower() for word in ["analyze", "describe", "what", "image"]):
        intent = "image_analysis"
    elif any(word in transcription.lower() for word in ["search", "find", "look for"]):
        intent = "image_search"

    return {"text": transcription, "intent": intent, "error": None}
