from elevenlabs.client import ElevenLabs
from elevenlabs import save

client = ElevenLabs(
    api_key="sk_a3643ade5edefe4eb4bfd33224713deef8b314f79e4a89ac"
)

def generate_audio(text):

    audio = client.text_to_speech.convert(
        voice_id="21m00Tcm4TlvDq8ikWAM",
        text=text
    )

    save(audio, "static/response.mp3")

    return "static/response.mp3"