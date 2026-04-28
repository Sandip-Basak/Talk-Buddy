import asyncio
import threading
import time
import io
import wave
import json
import os
import pyaudio
import pyperclip
import keyboard as kbd
from pynput import keyboard
import websockets
from openai import OpenAI
from dotenv import load_dotenv

# ==========================================
# CONFIGURATION & CONSTANTS
# ==========================================
load_dotenv()
API_KEY = os.getenv("OPENAI_API_KEY")

if not API_KEY:
    raise ValueError("OPENAI_API_KEY not found in .env file. Please set it before running.")

client = OpenAI(api_key=API_KEY)

HOTKEY_COMBINATION = {keyboard.Key.ctrl_l, keyboard.Key.cmd} # Left Ctrl + Windows Key

# Audio Settings
CHUNK = 1024
FORMAT = pyaudio.paInt16
CHANNELS = 1
RATE = 16000

# ==========================================
# GLOBAL STATE
# ==========================================
audio_queue = []
is_recording = False
current_keys = set()
ws_clients = set()
p = pyaudio.PyAudio()

# ==========================================
# WEBSOCKET SERVER (UI IPC)
# ==========================================
async def broadcast_state(state):
    """Sends current state (idle, recording, processing) to Tauri UI."""
    if not ws_clients:
        return
    message = json.dumps({"state": state})
    tasks = [asyncio.create_task(ws.send(message)) for ws in ws_clients]
    await asyncio.gather(*tasks, return_exceptions=True)

async def ws_handler(websocket):
    """Handles incoming WebSocket connections."""
    ws_clients.add(websocket)
    try:
        await websocket.send(json.dumps({"state": "idle"}))
        await websocket.wait_closed()
    finally:
        ws_clients.remove(websocket)

async def start_ws_server():
    print("[SYSTEM] WebSocket Server starting on ws://localhost:8765")
    async with websockets.serve(ws_handler, "localhost", 8765):
        await asyncio.Future()

# ==========================================
# AUDIO & API PIPELINE
# ==========================================
def record_audio():
    """Records audio while hotkey is held."""
    global is_recording
    
    stream = p.open(format=FORMAT, channels=CHANNELS, rate=RATE, input=True, frames_per_buffer=CHUNK)
    frames = []
    
    asyncio.run_coroutine_threadsafe(broadcast_state("recording"), ws_loop)
    print("\n[AUDIO] Recording started...")

    while is_recording:
        data = stream.read(CHUNK)
        frames.append(data)
        
    print("[AUDIO] Recording stopped.")
    stream.stop_stream()
    stream.close()

    # Save to RAM buffer
    audio_buffer = io.BytesIO()
    wf = wave.open(audio_buffer, 'wb')
    wf.setnchannels(CHANNELS)
    wf.setsampwidth(p.get_sample_size(FORMAT))
    wf.setframerate(RATE)
    wf.writeframes(b''.join(frames))
    wf.close()
    
    # OpenAI API requires the file-like object to have a 'name' attribute ending in a supported format
    audio_buffer.name = "dictation.wav" 
    audio_buffer.seek(0)
    audio_queue.append(audio_buffer)
    
    # Trigger cloud processing
    threading.Thread(target=process_audio_queue).start()

def process_audio_queue():
    """Sends audio to Whisper API, then streams text from GPT-4o-mini."""
    if not audio_queue:
        return
        
    asyncio.run_coroutine_threadsafe(broadcast_state("processing"), ws_loop)
    audio_buffer = audio_queue.pop(0)
    
    start_time = time.time()
    
    try:
        # 1. Speech-to-Text via Whisper API
        print("[API] Sending audio to Whisper-1...")
        transcript = client.audio.transcriptions.create(
            model="whisper-1", 
            file=audio_buffer, 
            language="en", # <--- FIX 1: Force English alphabet for all phonetics
            # FIX 2: Stronger Benglish + Hinglish phonetic prompt
            prompt="Umm, achha, theek hai, aami jabo, kintu tumi ki bolcho? Let's do this." 
        )
        raw_text = transcript.text.strip()
        
        if not raw_text:
            print("[API] No speech detected.")
            asyncio.run_coroutine_threadsafe(broadcast_state("idle"), ws_loop)
            return
            
        print(f"[WHISPER]: {raw_text}")
        
        # 2. Formatting via GPT-4o-mini (WITH STREAMING)
        print("[API] Streaming formatting via GPT-4o-mini...")
        
        # FIX 3: Transliteration Failsafe added to System Prompt
        system_prompt = (
            "You are a dictation formatting engine. The user will speak in English, "
            "Hinglish, or Benglish. Your ONLY job is to add punctuation, fix spelling "
            "mistakes in Romanized words, and remove filler words (um, uh, achha, matlab). "
            "CRITICAL RULES:\n"
            "1. DO NOT translate the meaning to English.\n"
            "2. If the input contains native Bengali or Hindi script (e.g., বাংলা or हिंदी), "
            "you MUST transliterate it into Romanized English alphabet (Benglish/Hinglish).\n"
            "3. Output the exact mixed-language string back."
        )
        
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": raw_text}
            ],
            temperature=0.0,
            stream=True 
        )
        
        # 3. Real-time OS Injection (Type as it thinks)
        print(f"[LLM OUTPUT]: ", end="", flush=True)
        for chunk in response:
            if chunk.choices[0].delta.content is not None:
                text_chunk = chunk.choices[0].delta.content
                print(text_chunk, end="", flush=True)
                
                # Instantly write the token to the active window
                kbd.write(text_chunk, delay=0) 
                
        print() # Add a newline to the console when stream is done
        
    except Exception as e:
        print(f"[ERROR] API Request failed: {e}")
    finally:
        print(f"[SYSTEM] Total processing time: {time.time() - start_time:.2f}s")
        asyncio.run_coroutine_threadsafe(broadcast_state("idle"), ws_loop)

# ==========================================
# HOTKEY MONITORS
# ==========================================
def on_press(key):
    global is_recording, current_keys
    current_keys.add(key)
    
    if all(k in current_keys for k in HOTKEY_COMBINATION):
        if not is_recording:
            is_recording = True
            threading.Thread(target=record_audio).start()

def on_release(key):
    global is_recording, current_keys
    try:
        current_keys.remove(key)
    except KeyError:
        pass
        
    if is_recording and not all(k in current_keys for k in HOTKEY_COMBINATION):
        is_recording = False

# ==========================================
# ENTRY POINT
# ==========================================
if __name__ == "__main__":
    print("="*50)
    print(" QubitOne Cloud Daemon Initializing...")
    print("="*50)
    
    listener = keyboard.Listener(on_press=on_press, on_release=on_release)
    listener.start()
    
    ws_loop = asyncio.new_event_loop()
    asyncio.set_event_loop(ws_loop)
    try:
        ws_loop.run_until_complete(start_ws_server())
    except KeyboardInterrupt:
        print("\n[SYSTEM] Shutting down daemon...")
        listener.stop()
        p.terminate()