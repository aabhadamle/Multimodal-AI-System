import os
import tempfile
from openai import OpenAI

# the newest OpenAI model is "gpt-4o" which was released May 13, 2024.
# do not change this unless explicitly requested by the user
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "your-openai-api-key-here")
client = OpenAI(api_key=OPENAI_API_KEY)


def transcribe_audio(audio_file_path: str) -> str:
    """
    Transcribe audio file to text using OpenAI Whisper
    """
    try:
        with open(audio_file_path, "rb") as audio_file:
            response = client.audio.transcriptions.create(
                model="whisper-1",
                file=audio_file
            )
        return response.text
    except Exception as e:
        return f"Error transcribing audio: {str(e)}"


def record_audio():
    """
    Placeholder for audio recording functionality
    In a full implementation, this would use pyaudio or streamlit-audio-recorder
    """
    # This is a placeholder - actual implementation would require
    # additional packages like pyaudio for recording
    # For Streamlit, you'd typically use streamlit-audio-recorder
    pass


def text_to_speech(text: str, output_path: str = None) -> str:
    """
    Convert text to speech using OpenAI TTS
    """
    try:
        if not output_path:
            output_path = tempfile.mktemp(suffix=".mp3")
        
        response = client.audio.speech.create(
            model="tts-1",
            voice="alloy",
            input=text
        )
        
        response.stream_to_file(output_path)
        return output_path
        
    except Exception as e:
        return f"Error generating speech: {str(e)}"


def process_voice_command(audio_file_path: str) -> dict:
    """
    Process voice command by transcribing and analyzing intent
    """
    try:
        # Transcribe audio
        transcription = transcribe_audio(audio_file_path)
        
        if transcription.startswith("Error"):
            return {"error": transcription, "text": None, "intent": None}
        
        # Simple intent analysis (could be enhanced with more sophisticated NLP)
        intent = "general_chat"
        if any(word in transcription.lower() for word in ["analyze", "describe", "what", "image"]):
            intent = "image_analysis"
        elif any(word in transcription.lower() for word in ["search", "find", "look for"]):
            intent = "image_search"
        
        return {
            "text": transcription,
            "intent": intent,
            "error": None
        }
        
    except Exception as e:
        return {"error": str(e), "text": None, "intent": None}
