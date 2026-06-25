import os
import traceback
import requests
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

from pdf_loader import load_and_split_pdf
from vector_store import get_vectorstore
from rag_chain import stream_answer

app = FastAPI(title="Voice-to-Voice RAG Chatbot API")

# CORS Configuration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ⚠️ REMINDER: Revoke this API key string inside your ElevenLabs developer platform
ELEVENLABS_API_KEY = "sk_a3643ade5edefe4eb4bfd33224713deef8b314f79e4a89ac"

# Load RAG once when server starts
PDF_PATH = "data/Rag.pdf"

print("Loading PDF...")
chunks = load_and_split_pdf(PDF_PATH)

print("Loading Vector Store...")
vectorstore = get_vectorstore(chunks)

print("RAG Ready!")


@app.get("/")
def home():
    return {"message": "Voice RAG API Running"}


@app.post("/chat")
async def chat(file: UploadFile = File(...)):
    """
    Accepts incoming user audio, converts it via Scribe STT, runs the text through 
    the local RAG pipeline context, and returns a dynamic conversational audio stream.
    """
    temp_audio_path = f"temp_{file.filename}"
    try:
        # 1. Save incoming audio blob from the frontend
        with open(temp_audio_path, "wb") as buffer:
            buffer.write(await file.read())

        # 2. Speech-to-Text via Raw HTTP Request
        print("Sending audio to ElevenLabs STT...")
        stt_url = "https://api.elevenlabs.io/v1/speech-to-text"
        stt_headers = {"xi-api-key": ELEVENLABS_API_KEY}
        
        with open(temp_audio_path, "rb") as audio_file:
            stt_files = {"file": (file.filename, audio_file, "audio/webm")}
            stt_data = {"model_id": "scribe_v2"}
            
            stt_response = requests.post(stt_url, headers=stt_headers, files=stt_files, data=stt_data)
        
        # Clean up temporary file immediately after API consumption
        if os.path.exists(temp_audio_path):
            os.remove(temp_audio_path)

        if stt_response.status_code != 200:
            raise HTTPException(status_code=stt_response.status_code, detail=f"STT Error: {stt_response.text}")

        user_question = stt_response.json().get("text", "").strip()
        if not user_question:
            raise HTTPException(status_code=400, detail="Could not extract text from audio.")

        print(f"Transcribed Input Question: {user_question}")

        # 3. Process through your local RAG Pipeline
        full_response_text = ""
        for token in stream_answer(vectorstore, user_question):
            full_response_text += token

        print(f"RAG Generated Answer: {full_response_text}")

        # 4. Dynamically fetch active voices from your specific account
        print("Fetching available voices from account...")
        voices_url = "https://api.elevenlabs.io/v1/voices"
        voices_headers = {"xi-api-key": ELEVENLABS_API_KEY}
        voices_response = requests.get(voices_url, headers=voices_headers)
        
        # Hardcoded system fallback identifier if account fetch returns empty
        voice_id = "21m00Tcm4TlvDq8ikWAM" 
        
        if voices_response.status_code == 200:
            available_voices = voices_response.json().get("voices", [])
            if available_voices:
                # Use the very first active voice listed in your dashboard workspace
                voice_id = available_voices[0].get("voice_id")
                print(f"Dynamically selected active voice: {available_voices[0].get('name')} ({voice_id})")
            else:
                print("No custom or pre-made voices found in account list. Using system fallback.")
        else:
            print(f"Failed to fetch account voices (Status {voices_response.status_code}). Using system fallback.")

        # 5. Text-to-Speech via Raw Streaming HTTP Request using the dynamic voice_id
        print("Sending text to ElevenLabs TTS...")
        tts_url = f"https://api.elevenlabs.io/v1/text-to-speech/{voice_id}/stream"
        
        tts_headers = {
            "xi-api-key": "sk_a3643ade5edefe4eb4bfd33224713deef8b314f79e4a89ac",
            "Content-Type": "application/json"
        }
        tts_data = {
            "text": full_response_text,
            "model_id": "eleven_flash_v2_5",
            "output_format": "mp3_44100_128"
        }

        # Request with stream=True to process binary chunks on the fly
        tts_response = requests.post(tts_url, headers=tts_headers, json=tts_data, stream=True)

        if tts_response.status_code != 200:
            raise HTTPException(status_code=tts_response.status_code, detail=f"TTS Error: {tts_response.text}")

        # 6. Yield raw audio chunks straight to the frontend player
        def generate_audio_chunks():
            for chunk in tts_response.iter_content(chunk_size=4096):
                if chunk:
                    yield chunk

        return StreamingResponse(
            generate_audio_chunks(),
            media_type="audio/mpeg"
        )

    except Exception as e:
        traceback.print_exc()
        if os.path.exists(temp_audio_path):
            os.remove(temp_audio_path)
        raise HTTPException(status_code=500, detail=str(e))