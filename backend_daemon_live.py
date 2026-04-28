import asyncio
import threading
import time
import queue
import json
import os
import base64
import pyaudio
import keyboard as kbd
from pynput import keyboard
import websockets
from dotenv import load_dotenv

# ==========================================
# CONFIGURATION & CONSTANTS
# ==========================================
load_dotenv()
API_KEY = os.getenv("OPENAI_API_KEY")

if not API_KEY:
    raise ValueError("OPENAI_API_KEY not found in .env file. Please set it before running.")

HOTKEY_COMBINATION = {keyboard.Key.ctrl_l, keyboard.Key.cmd} # Left Ctrl + Windows Key

# Audio Settings (Strict requirements for OpenAI Realtime API)
CHUNK = 1024
FORMAT = pyaudio.paInt16
CHANNELS = 1
RATE = 24000 # MUST be 24kHz

# ==========================================
# GLOBAL STATE
# ==========================================
audio_queue = queue.Queue()
is_recording = False
is_processing = False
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
    """Handles incoming WebSocket connections from Tauri UI."""
    ws_clients.add(websocket)
    try:
        await websocket.send(json.dumps({"state": "idle"}))
        await websocket.wait_closed()
    finally:
        ws_clients.remove(websocket)

async def start_ws_server():
    print("[SYSTEM] Local UI WebSocket Server starting on ws://localhost:8765")
    async with websockets.serve(ws_handler, "localhost", 8765):
        await asyncio.Future()

# ==========================================
# OPENAI REALTIME WEBSOCKET PIPELINE
# ==========================================
async def process_realtime_stream():
    """Connects to OpenAI, streams audio while speaking, and streams text back."""
    global is_processing
    is_processing = True
    
    # Use the mini-realtime model alias. It is cheaper and won't deprecate like the dated string.
    url = "wss://api.openai.com/v1/realtime?model=gpt-4o-mini-realtime-preview"
    headers = {
        "Authorization": f"Bearer {API_KEY}",
        "OpenAI-Beta": "realtime=v1"
    }

    try:
        print("[API] Connecting to OpenAI Realtime WebSocket...")
        async with websockets.connect(url, additional_headers=headers) as ws:
            
            # 1. Configure the AI's behavior
            system_instruction = (
                "You are a lightning-fast dictation formatting engine. "
                "The user will speak in English, Hinglish, or Benglish. "
                "Your ONLY job is to output the exact spoken text with proper punctuation, "
                "fixed spelling in Romanized words, and without filler words (um, uh). "
                "DO NOT translate to English. Output ONLY the formatted text. "
                "Do not add conversational replies or answer questions."
            )
            
            await ws.send(json.dumps({
                "type": "session.update",
                "session": {
                    "modalities": ["text"],
                    "instructions": system_instruction,
                    "input_audio_format": "pcm16",
                    "turn_detection": None # We control when it processes via hotkey release
                }
            }))

            print("[API] Connected. Streaming raw audio to cloud...")

            # 2. Upload audio chunks as they arrive in the queue
            while True:
                # Retrieve from background thread safely
                chunk = await ws_loop.run_in_executor(None, audio_queue.get)
                
                if chunk == b"EOF":
                    break
                    
                # OpenAI requires raw pcm16 bytes encoded in base64
                base64_audio = base64.b64encode(chunk).decode("utf-8")
                await ws.send(json.dumps({
                    "type": "input_audio_buffer.append",
                    "audio": base64_audio
                }))

            # 3. Hotkey released. Lock the buffer and request generation.
            await broadcast_state("processing")
            start_typing_time = time.time()
            
            await ws.send(json.dumps({"type": "input_audio_buffer.commit"}))
            await ws.send(json.dumps({
                "type": "response.create",
                "response": {"modalities": ["text"]}
            }))

            # 4. Stream and inject text instantly
            print("[LLM OUTPUT]: ", end="", flush=True)
            async for message in ws:
                data = json.loads(message)
                
                if data["type"] == "response.text.delta":
                    text_chunk = data["delta"]
                    print(text_chunk, end="", flush=True)
                    kbd.write(text_chunk, delay=0) # Inject instantly into OS
                    
                elif data["type"] == "error":
                    print(f"\n[ERROR] OpenAI: {data['error']['message']}")
                    break
                    
                elif data["type"] == "response.done":
                    break

            print(f"\n[SYSTEM] Typing latency (TTFT): {time.time() - start_typing_time:.2f}s")

    except Exception as e:
        print(f"[ERROR] Realtime connection failed: {e}")
    finally:
        is_processing = False
        await broadcast_state("idle")
        # Clear the queue for the next run
        while not audio_queue.empty():
            audio_queue.get_nowait()

# ==========================================
# AUDIO RECORDING THREAD
# ==========================================
def record_audio():
    """Runs on a background thread. Captures mic data and queues it."""
    global is_recording
    
    stream = p.open(format=FORMAT, channels=CHANNELS, rate=RATE, input=True, frames_per_buffer=CHUNK)
    
    # Notify UI and start the cloud pipeline concurrently
    asyncio.run_coroutine_threadsafe(broadcast_state("recording"), ws_loop)
    asyncio.run_coroutine_threadsafe(process_realtime_stream(), ws_loop)
    
    print("\n[AUDIO] Microphone active. Buffering...")

    while is_recording:
        data = stream.read(CHUNK)
        audio_queue.put(data)
        
    print("[AUDIO] Hotkey released.")
    stream.stop_stream()
    stream.close()

    # Send the End-Of-File flag to trigger AI generation
    audio_queue.put(b"EOF")

# ==========================================
# HOTKEY MONITORS
# ==========================================
def on_press(key):
    global is_recording, current_keys, is_processing
    current_keys.add(key)
    
    if all(k in current_keys for k in HOTKEY_COMBINATION):
        if not is_recording and not is_processing:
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
    print(" QubitOne Realtime API Daemon Initializing...")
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