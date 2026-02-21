import torch
import numpy as np
import pyaudio
import wave
import tempfile
import os
import sys
import json
import boto3
import time
import sqlite3
import argparse
import subprocess
import webbrowser
import re
from pathlib import Path
from collections import deque
from kokoro import KPipeline
from queue import Queue
from threading import Thread, Event
from pedalboard import Pedalboard, Compressor, Reverb, Limiter, Distortion, HighShelfFilter, LowShelfFilter, PeakFilter
from faster_whisper import WhisperModel
from flask import Flask, render_template, request, jsonify
import webrtcvad
from langchain_text_splitters import RecursiveCharacterTextSplitter

os.environ['PYGAME_HIDE_SUPPORT_PROMPT'] = '1'

DIRECTORY_SHORTCUTS = {
    'HOME': str(Path.home()),
    'DESKTOP': str(Path.home() / 'Desktop'),
    'DOCUMENTS': str(Path.home() / 'Documents'),
    'DOWNLOADS': str(Path.home() / 'Downloads')
}

SAFE_READ_COMMANDS = ['ls', 'cat', 'head', 'tail', 'grep', 'find', 'du', 'df', 'pwd', 'echo', 'wc', 'sort', 'uniq', 'diff', 'file', 'stat', 'which', 'whereis', 'locate', 'tree', 'less', 'more']

class VectorStore:
    def __init__(self, db_path='vectors.db'):
        self.conn = sqlite3.connect(db_path, check_same_thread=False)
        self.conn.execute('''CREATE TABLE IF NOT EXISTS embeddings
                            (id INTEGER PRIMARY KEY, text TEXT, embedding TEXT, metadata TEXT)''')
        self.conn.commit()
    
    def add(self, text, embedding, metadata):
        self.conn.execute('INSERT INTO embeddings (text, embedding, metadata) VALUES (?, ?, ?)',
                         (text, json.dumps(embedding), json.dumps(metadata)))
        self.conn.commit()
    
    def search(self, query_embedding, top_k=5):
        cursor = self.conn.execute('SELECT text, embedding, metadata FROM embeddings')
        results = []
        for text, emb_str, meta_str in cursor:
            emb = json.loads(emb_str)
            similarity = np.dot(query_embedding, emb) / (np.linalg.norm(query_embedding) * np.linalg.norm(emb))
            results.append((similarity, text, json.loads(meta_str)))
        results.sort(reverse=True)
        return results[:top_k]
    
    def close(self):
        self.conn.close()

class Capability:
    def __init__(self, capability_id, description, handler):
        self.capability_id = capability_id
        self.description = description
        self.handler = handler
    
    def execute(self, payload):
        return self.handler(payload)

class CapabilityManager:
    def __init__(self):
        self.vector_store = VectorStore()
        self.capabilities = {}
        self.text_splitter = RecursiveCharacterTextSplitter(chunk_size=200, chunk_overlap=50)
        self._register_default_capabilities()
    
    def _create_embedding(self, text):
        words = text.lower().split()
        vec = np.zeros(100)
        for i, word in enumerate(words[:100]):
            vec[i] = hash(word) % 1000 / 1000.0
        return vec.tolist()
    
    def _register_default_capabilities(self):
        shell_desc = """# Shell Command Execution

Execute shell commands on the system. This capability allows running terminal commands.

## Safe Commands (No Permission Required)
The following commands are whitelisted and can run without user permission:
- `ls`: List directory contents
- `cat`, `head`, `tail`, `less`, `more`: View file contents
- `grep`: Search text patterns
- `find`: Search for files
- `du`, `df`: Check disk usage
- `pwd`: Print working directory
- `echo`: Display text
- `wc`, `sort`, `uniq`: Text processing
- `diff`: Compare files
- `file`, `stat`: File information
- `which`, `whereis`, `locate`: Find programs
- `tree`: Display directory structure

## Unsafe Commands (Permission Required)
All other commands require user permission, including:
- Write operations: `rm`, `mv`, `cp`, `chmod`, `chown`
- Redirections: `>`, `>>`, `tee`
- Dangerous operations: `dd`, `mkfs`

## Usage
Provide the command as a string payload."""
        
        google_desc = """# Google Search

Open a Google search in the default web browser.

## Features
- Opens browser with search query
- Automatically formats query for URL
- Uses default system browser

## Usage
Provide search query as string payload."""
        
        browser_desc = """# Open Browser

Open a specific URL in the default web browser.

## Features
- Opens any valid URL
- Uses default system browser
- Supports http, https, and other protocols

## Usage
Provide URL as string payload."""
        
        self.register(Capability('shell_command', shell_desc, self._shell_command_handler))
        self.register(Capability('google_search', google_desc, self._google_search_handler))
        self.register(Capability('open_browser', browser_desc, self._open_browser_handler))
    
    def register(self, capability):
        self.capabilities[capability.capability_id] = capability
        chunks = self.text_splitter.split_text(capability.description)
        for chunk in chunks:
            embedding = self._create_embedding(chunk)
            self.vector_store.add(chunk, embedding, {'capability_id': capability.capability_id})
    
    def find_top_chunks(self, query, top_k=5):
        query_emb = self._create_embedding(query)
        return self.vector_store.search(query_emb, top_k=top_k)
    
    def _is_safe_command(self, command):
        # Check for dangerous write operations (but allow stderr redirect 2>)
        if any(danger in command for danger in ['rm ', 'mv ', 'cp ', 'chmod', 'chown', 'dd ', 'mkfs', ' >', '>>', 'tee']):
            # Allow 2> for stderr redirect
            if '2>' not in command or ' >' in command or command.count('>') > command.count('2>'):
                return False
        pipe_parts = command.split('|')
        for part in pipe_parts:
            cmd_parts = part.strip().split()
            if not cmd_parts:
                continue
            base_cmd = cmd_parts[0].split('/')[-1]
            if base_cmd not in SAFE_READ_COMMANDS:
                return False
        return True
    
    def _shell_command_handler(self, payload):
        command = payload if isinstance(payload, str) else payload.get('command', '')
        if not self._is_safe_command(command):
            return {'status': 'permission_required', 'message': f"Command '{command}' requires permission (write operation)"}
        try:
            result = subprocess.run(command, shell=True, capture_output=True, text=True, timeout=10)
            output = result.stdout if result.returncode == 0 else result.stderr
            return {'status': 'success', 'output': output.strip()}
        except Exception as e:
            return {'status': 'error', 'message': str(e)}
    
    def _google_search_handler(self, payload):
        query = payload if isinstance(payload, str) else payload.get('query', '')
        if not query:
            return {'status': 'error', 'message': 'No search query provided'}
        url = f"https://www.google.com/search?q={query.replace(' ', '+')}"
        webbrowser.open(url)
        return {'status': 'success', 'message': f"Opened Google search for: {query}"}
    
    def _open_browser_handler(self, payload):
        url = payload if isinstance(payload, str) else payload.get('url', 'https://www.google.com')
        webbrowser.open(url)
        return {'status': 'success', 'message': f"Opened: {url}"}
if sys.platform == 'linux':
    from ctypes import *
    ERROR_HANDLER_FUNC = CFUNCTYPE(None, c_char_p, c_int, c_char_p, c_int, c_char_p)
    def py_error_handler(filename, line, function, err, fmt):
        pass
    c_error_handler = ERROR_HANDLER_FUNC(py_error_handler)
    try:
        asound = cdll.LoadLibrary('libasound.so.2')
        asound.snd_lib_error_set_handler(c_error_handler)
    except:
        pass


class StreamingSpeaker:
    def __init__(self, voice_type='female', device=None, aws_region='ap-south-1'):
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.sample_rate = 24000
        self.pipeline = KPipeline(lang_code='a', device=self.device)
        self.whisper = WhisperModel('distil-large-v3', device=self.device, compute_type='float16' if self.device == 'cuda' else 'int8')
        self.bedrock = boto3.client('bedrock-runtime', region_name=aws_region)
        self.model_arn = 'arn:aws:bedrock:ap-south-1:510001431058:inference-profile/apac.anthropic.claude-sonnet-4-20250514-v1:0'
        self.conversation_history = []
        self.vad = webrtcvad.Vad(2)
        self.is_speaking = Event()
        self.stop_playback = Event()
        self.capability_manager = CapabilityManager()
        
        if voice_type == 'male':
            self.voice_1 = 'am_adam'
            self.voice_2 = 'am_michael'
        else:
            self.voice_1 = 'af_bella'
            self.voice_2 = 'af_sarah'
        
        self.hybrid_voice = self._blend_voices(self.voice_1, self.voice_2, 0.6)
        self.audio_queue = Queue(maxsize=10)
        self.stream = None
        self.p = None
        self.pedalboard = self._create_pedalboard()
    
    def _blend_voices(self, voice_1_name, voice_2_name, ratio):
        voice_1 = self.pipeline.load_voice(voice_1_name)
        voice_2 = self.pipeline.load_voice(voice_2_name)
        
        if isinstance(voice_1, torch.Tensor):
            voice_1 = voice_1.to(self.device)
            voice_2 = voice_2.to(self.device)
            return (voice_1 * ratio) + (voice_2 * (1 - ratio))
        return (voice_1 * ratio) + (voice_2 * (1 - ratio))
    
    def _create_pedalboard(self):
        return Pedalboard([
            PeakFilter(cutoff_frequency_hz=300, gain_db=-2.0, q=1.2),
            PeakFilter(cutoff_frequency_hz=4000, gain_db=-2.0, q=2.0),
            PeakFilter(cutoff_frequency_hz=6500, gain_db=-4.0, q=3.0),
            Compressor(threshold_db=-12.0, ratio=3.5, attack_ms=1.0, release_ms=60.0),
            Distortion(drive_db=1.8),
            Compressor(threshold_db=-20.0, ratio=1.4, attack_ms=25.0, release_ms=220.0),
            LowShelfFilter(cutoff_frequency_hz=120, gain_db=2.5, q=0.7),
            PeakFilter(cutoff_frequency_hz=200, gain_db=3.0, q=1.0),
            HighShelfFilter(cutoff_frequency_hz=12000, gain_db=1.5),
            Reverb(room_size=0.06, damping=0.9, wet_level=0.012, dry_level=0.988),
            Limiter(threshold_db=-3.0, release_ms=100.0),
        ])
    
    def _audio_player(self):
        while True:
            audio_data = self.audio_queue.get()
            if audio_data is None or self.stop_playback.is_set():
                break
            self.stream.write(audio_data)
    
    def speak(self, text, speed=0.9):
        print("[SPEAKING]")
        self.is_speaking.set()
        self.stop_playback.clear()
        
        self.p = pyaudio.PyAudio()
        self.stream = self.p.open(
            format=pyaudio.paInt16,
            channels=1,
            rate=self.sample_rate,
            output=True,
            frames_per_buffer=1024,
            output_device_index=None
        )
        
        player_thread = Thread(target=self._audio_player, daemon=True)
        player_thread.start()
        
        original_load = self.pipeline.load_voice
        self.pipeline.load_voice = lambda x: self.hybrid_voice
        
        generator = self.pipeline(text, voice=self.voice_1, speed=speed, split_pattern=r'\n+')
        
        for _, _, audio_tensor in generator:
            if self.stop_playback.is_set():
                break
            audio_numpy = audio_tensor.cpu().numpy() if isinstance(audio_tensor, torch.Tensor) else audio_tensor
            audio_numpy = audio_numpy.reshape(1, -1)
            processed = self.pedalboard(audio_numpy, self.sample_rate)
            audio_int16 = (processed[0] * 32767).astype(np.int16)
            self.audio_queue.put(audio_int16.tobytes())
        
        self.pipeline.load_voice = original_load
        
        self.audio_queue.put(None)
        player_thread.join()
        
        self.stream.stop_stream()
        self.stream.close()
        self.p.terminate()
        self.is_speaking.clear()
    
    def _clean_json(self, text):
        match = re.search(r'\{.*\}', text, re.DOTALL)
        if match:
            try:
                return json.loads(match.group())
            except:
                pass
        return None
    
    def _strip_markdown(self, text):
        text = re.sub(r'\*\*(.+?)\*\*', r'\1', text)  # Bold
        text = re.sub(r'\*(.+?)\*', r'\1', text)  # Italic
        text = re.sub(r'`(.+?)`', r'\1', text)  # Inline code
        text = re.sub(r'#+\s+', '', text)  # Headers
        text = re.sub(r'\[(.+?)\]\(.+?\)', r'\1', text)  # Links
        return text
    
    def _get_claude_response(self, user_text):
        print("[PROCESSING]")
        self.conversation_history.append({"role": "user", "content": user_text})
        
        # Step 1: Find relevant capability chunks
        top_chunks = self.capability_manager.find_top_chunks(user_text, top_k=5)
        context = "\n\n".join([f"Capability: {chunk[2].get('capability_id', 'unknown')}\n{chunk[1]}" for chunk in top_chunks])
        
        # Step 2: Query LLM with context
        system_prompt = f"""You are a voice assistant. Analyze the user query and respond with JSON.

Available capabilities:
{context}

Valid capability IDs: shell_command, google_search, open_browser

Response format:
{{
  "answer": "Brief confirmation of what you'll do",
  "steps": [
    {{"capabilityId": "shell_command", "payload": "ls -la"}}
  ]
}}

Rules:
- If no capability needed, return empty steps array and conversational answer
- If capabilities needed, answer should be brief (e.g. "Let me check that for you")
- Use shell_command for any terminal/shell operations
- capabilityId must exactly match: shell_command, google_search, or open_browser
- Return ONLY valid JSON"""
        
        payload = {
            "anthropic_version": "bedrock-2023-05-31",
            "max_tokens": 500,
            "temperature": 0.7,
            "system": system_prompt,
            "messages": self.conversation_history[-10:]
        }
        
        print("\n=== LLM REQUEST ===")
        print(json.dumps(payload, indent=2))
        print("==================\n")
        
        response = self.bedrock.invoke_model(modelId=self.model_arn, contentType="application/json", body=json.dumps(payload))
        response_body = json.loads(response['body'].read())
        
        print("\n=== LLM RESPONSE ===")
        print(json.dumps(response_body, indent=2))
        print("===================\n")
        
        assistant_text = response_body['content'][0]['text']
        
        # Step 3: Parse JSON
        parsed = self._clean_json(assistant_text)
        if not parsed:
            self.conversation_history.append({"role": "assistant", "content": assistant_text})
            return assistant_text
        
        answer = parsed.get('answer', '')
        steps = parsed.get('steps', [])
        
        # Strip markdown from answer
        answer = self._strip_markdown(answer)
        
        # Print steps table if present
        if steps:
            print("\n=== EXECUTION PLAN ===")
            print(f"{'Capability':<20} {'Payload':<60}")
            print("-" * 80)
            for step in steps:
                cap_id = step.get('capabilityId', 'unknown')
                payload = step.get('payload', '')
                print(f"{cap_id:<20} {payload:<60}")
            print("=" * 80 + "\n")
        
        # Step 3c: Print answer
        print(f"A: {answer}")
        
        # If no steps, we're done
        if not steps:
            self.conversation_history.append({"role": "assistant", "content": answer})
            return answer
        
        # If steps exist, return answer first for speaking, then execute
        return {"answer": answer, "steps": steps}
    def _execute_steps(self, steps):
        outputs = []
        for step in steps:
            cap_id = step.get('capabilityId')
            payload_data = step.get('payload')
            
            if cap_id not in self.capability_manager.capabilities:
                print(f"[WARNING] Unknown capability: {cap_id}")
                continue
            
            result = self.capability_manager.capabilities[cap_id].execute(payload_data)
            
            if isinstance(result, dict) and result.get('status') == 'permission_required':
                return result['message']
            
            outputs.append(str(result))
        
        if outputs:
            self.conversation_history.append({"role": "user", "content": f"Command results: {' '.join(outputs[:500])}"})
            
            summary_payload = {
                "anthropic_version": "bedrock-2023-05-31",
                "max_tokens": 200,
                "temperature": 0.7,
                "system": "Summarize the results briefly for voice output.",
                "messages": self.conversation_history[-10:]
            }
            
            print("\n=== SUMMARY REQUEST ===")
            print(json.dumps(summary_payload, indent=2))
            print("======================\n")
            
            summary_response = self.bedrock.invoke_model(modelId=self.model_arn, contentType="application/json", body=json.dumps(summary_payload))
            summary_body = json.loads(summary_response['body'].read())
            
            print("\n=== SUMMARY RESPONSE ===")
            print(json.dumps(summary_body, indent=2))
            print("=======================\n")
            
            summary = summary_body['content'][0]['text']
            summary = self._strip_markdown(summary)
            return summary
        return None
    
    def listen_with_vad(self):
        print("[LISTENING]")
        p = pyaudio.PyAudio()
        stream = p.open(format=pyaudio.paInt16, channels=1, rate=16000, input=True, frames_per_buffer=320)
        
        preroll_buffer = deque(maxlen=25)
        speech_frames = []
        is_speech_active = False
        silence_frames = 0
        silence_threshold = 40
        
        try:
            while not self.is_speaking.is_set():
                frame = stream.read(320, exception_on_overflow=False)
                preroll_buffer.append(frame)
                
                is_speech = self.vad.is_speech(frame, 16000)
                
                if is_speech:
                    if not is_speech_active:
                        speech_frames = list(preroll_buffer)
                        is_speech_active = True
                    else:
                        speech_frames.append(frame)
                    silence_frames = 0
                elif is_speech_active:
                    speech_frames.append(frame)
                    silence_frames += 1
                    
                    if silence_frames > silence_threshold:
                        break
        finally:
            stream.stop_stream()
            stream.close()
            p.terminate()
        
        if speech_frames:
            with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as f:
                wf = wave.open(f.name, 'wb')
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(16000)
                wf.writeframes(b''.join(speech_frames))
                wf.close()
                
                segments, _ = self.whisper.transcribe(f.name, beam_size=5)
                return ' '.join([seg.text for seg in segments])
        return ""


app = Flask(__name__)
speaker_instance = None

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/transcribe', methods=['POST'])
def transcribe():
    audio_file = request.files['audio']
    with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as f:
        audio_file.save(f.name)
        segments, _ = speaker_instance.whisper.transcribe(f.name, beam_size=5)
        text = ' '.join([seg.text for seg in segments])
        os.unlink(f.name)
    return jsonify({'text': text})

@app.route('/process', methods=['POST'])
def process():
    user_text = request.json.get('text', '')
    if user_text.strip():
        response = speaker_instance._get_claude_response(user_text)
        return jsonify({'response': response})
    return jsonify({'response': ''})

@app.route('/synthesize', methods=['POST'])
def synthesize():
    text = request.json.get('text', '')
    if not text:
        return jsonify({'audio': []})
    
    speaker_instance.is_speaking.set()
    original_load = speaker_instance.pipeline.load_voice
    speaker_instance.pipeline.load_voice = lambda x: speaker_instance.hybrid_voice
    
    audio_chunks = []
    generator = speaker_instance.pipeline(text, voice=speaker_instance.voice_1, speed=0.9, split_pattern=r'\n+')
    
    for _, _, audio_tensor in generator:
        audio_numpy = audio_tensor.cpu().numpy() if isinstance(audio_tensor, torch.Tensor) else audio_tensor
        audio_numpy = audio_numpy.reshape(1, -1)
        processed = speaker_instance.pedalboard(audio_numpy, speaker_instance.sample_rate)
        audio_int16 = (processed[0] * 32767).astype(np.int16)
        audio_chunks.append(audio_int16.tolist())
    
    speaker_instance.pipeline.load_voice = original_load
    speaker_instance.is_speaking.clear()
    
    return jsonify({'audio': audio_chunks, 'sample_rate': speaker_instance.sample_rate})

def run_cli():
    speaker = StreamingSpeaker()
    print("Voice assistant started. Speak naturally...\n")
    
    while True:
        try:
            user_text = speaker.listen_with_vad()
            if user_text.strip():
                print(f"You: {user_text}")
                response = speaker._get_claude_response(user_text)
                
                # Check if response has steps to execute
                if isinstance(response, dict) and 'steps' in response:
                    answer = response['answer']
                    steps = response['steps']
                    
                    # Speak answer first
                    print(f"Assistant: {answer}")
                    speaker.speak(answer)
                    
                    # Then execute and get summary
                    summary = speaker._execute_steps(steps)
                    if summary:
                        print(f"Assistant: {summary}")
                        speaker.speak(summary)
                        speaker.conversation_history.append({"role": "assistant", "content": f"{answer} {summary}"})
                else:
                    print(f"Assistant: {response}")
                    speaker.speak(response)
                print()
        except KeyboardInterrupt:
            print("\nStopped.")
            break

def run_web():
    global speaker_instance
    speaker_instance = StreamingSpeaker()
    print("Starting web interface on http://localhost:5000")
    app.run(debug=False, port=5000, threaded=True, host='0.0.0.0')

def main():
    parser = argparse.ArgumentParser(description='Voice Assistant')
    parser.add_argument('--mode', choices=['cli', 'web'], default='cli', help='Run mode: cli or web')
    args = parser.parse_args()
    
    if args.mode == 'web':
        run_web()
    else:
        run_cli()

if __name__ == '__main__':
    main()
