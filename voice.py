# complete_memorial_app.py - Single file with both backend and frontend
from flask import Flask, request, jsonify, send_file, render_template_string
from flask_cors import CORS
import os
import re
import torch
from TTS.api import TTS
from pydub import AudioSegment
import shutil
from werkzeug.utils import secure_filename
import docx2txt
import PyPDF2
from datetime import datetime
import threading
import uuid
import base64
import anthropic
import json

app = Flask(__name__)
app.secret_key = 'your-secret-key-here'
CORS(app)

# Claude API client
client = anthropic.Anthropic(
    api_key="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"
)

# Configuration
UPLOAD_FOLDER = 'uploads'
OUTPUT_FOLDER = 'outputs'
CHUNKS_FOLDER = 'chunks'
PHOTOS_FOLDER = 'photos'
DOCUMENTS_FOLDER = 'documents'
ALLOWED_AUDIO_EXTENSIONS = {'wav'}
ALLOWED_TEXT_EXTENSIONS = {'txt', 'pdf', 'docx'}
ALLOWED_IMAGE_EXTENSIONS = {'jpg', 'jpeg', 'png', 'gif', 'bmp'}

# Create necessary directories
for folder in [UPLOAD_FOLDER, OUTPUT_FOLDER, CHUNKS_FOLDER, PHOTOS_FOLDER, DOCUMENTS_FOLDER]:
    os.makedirs(folder, exist_ok=True)

active_jobs = {}
tts_model = None

def allowed_file(filename, allowed_extensions):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in allowed_extensions

def load_tts_model():
    global tts_model
    if tts_model is None:
        use_gpu = torch.cuda.is_available()
        print(f"Loading XTTS model on {'GPU' if use_gpu else 'CPU'}...")
        tts_model = TTS(model_name="tts_models/multilingual/multi-dataset/xtts_v2", progress_bar=True, gpu=use_gpu)
    return tts_model

def extract_text_from_file(file_path):
    _, ext = os.path.splitext(file_path)
    ext = ext.lower()
    
    if ext == '.txt':
        with open(file_path, 'r', encoding='utf-8') as f:
            return f.read()
    elif ext == '.pdf':
        text = ""
        with open(file_path, 'rb') as f:
            pdf_reader = PyPDF2.PdfReader(f)
            for page in pdf_reader.pages:
                text += page.extract_text() + "\n"
        return text
    elif ext == '.docx':
        return docx2txt.process(file_path)
    else:
        raise ValueError(f"Unsupported file format: {ext}")

def encode_image_to_base64(file_path):
    with open(file_path, 'rb') as image_file:
        return base64.b64encode(image_file.read()).decode('utf-8')

def get_image_mime_type(file_path):
    ext = os.path.splitext(file_path)[1].lower()
    mime_types = {
        '.jpg': 'image/jpeg', '.jpeg': 'image/jpeg',
        '.png': 'image/png', '.gif': 'image/gif', '.bmp': 'image/bmp'
    }
    return mime_types.get(ext, 'image/jpeg')

def preprocess_text(text):
    text = text.replace('\n', ' ')
    text = re.sub(r'\s+', ' ', text)
    raw_sentences = re.split(r'(?<=[.?!])\s+', text.strip())
    return [s.strip() for s in raw_sentences if len(s.strip().split()) > 3]

def estimate_processing_time(text_length, words_per_minute=150):
    reading_time_minutes = text_length / (words_per_minute * 5)
    processing_time_minutes = reading_time_minutes * 2.5
    return max(1, int(processing_time_minutes))

def generate_voice_clone(job_id, reference_audio_path, text, language="en"):
    try:
        active_jobs[job_id]['status'] = 'processing'
        active_jobs[job_id]['progress'] = 0
        
        tts = load_tts_model()
        sentences = preprocess_text(text)
        total_sentences = len(sentences)
        
        if total_sentences == 0:
            active_jobs[job_id]['status'] = 'error'
            active_jobs[job_id]['error'] = 'No valid sentences found in text'
            return
        
        active_jobs[job_id]['total_sentences'] = total_sentences
        job_chunks_folder = os.path.join(CHUNKS_FOLDER, job_id)
        os.makedirs(job_chunks_folder, exist_ok=True)
        
        for idx, sentence in enumerate(sentences):
            chunk_path = os.path.join(job_chunks_folder, f"chunk_{idx:03}.wav")
            
            tts.tts_to_file(
                text=sentence,
                file_path=chunk_path,
                speaker_wav=reference_audio_path,
                language=language,
                split_sentences=False
            )
            
            progress = int(((idx + 1) / total_sentences) * 80)
            active_jobs[job_id]['progress'] = progress
            active_jobs[job_id]['current_sentence'] = idx + 1
        
        active_jobs[job_id]['status'] = 'combining'
        active_jobs[job_id]['progress'] = 85
        
        final_audio = AudioSegment.empty()
        for idx in range(total_sentences):
            chunk_path = os.path.join(job_chunks_folder, f"chunk_{idx:03}.wav")
            chunk = AudioSegment.from_wav(chunk_path)
            final_audio += chunk
        
        output_filename = f"narration_{job_id}.wav"
        output_path = os.path.join(OUTPUT_FOLDER, output_filename)
        final_audio.export(output_path, format="wav")
        
        shutil.rmtree(job_chunks_folder)
        
        active_jobs[job_id]['status'] = 'completed'
        active_jobs[job_id]['progress'] = 100
        active_jobs[job_id]['output_file'] = output_filename
        active_jobs[job_id]['completed_at'] = datetime.now().isoformat()
        
    except Exception as e:
        active_jobs[job_id]['status'] = 'error'
        active_jobs[job_id]['error'] = str(e)

# HTML Template with complete app
HTML_TEMPLATE = '''
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Beyond the Grave - Memorial App</title>
    <script src="https://cdn.tailwindcss.com"></script>
    <style>
        .animate-bounce {
            animation: bounce 1s infinite;
        }
        @keyframes bounce {
            0%, 20%, 50%, 80%, 100% { transform: translateY(0); }
            40% { transform: translateY(-10px); }
            60% { transform: translateY(-5px); }
        }
        .floating-chat {
            position: fixed;
            bottom: 20px;
            right: 20px;
            z-index: 1000;
        }
        .chat-messages {
            max-height: 300px;
            overflow-y: auto;
        }
        .drag-over {
            background-color: #f3f4f6;
            border: 2px dashed #8b5cf6;
        }
        .file-message {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            border-radius: 12px;
            padding: 12px;
            margin: 8px 0;
        }
        .ai-analyzing {
            background: #fef3c7;
            border: 1px solid #f59e0b;
            border-radius: 8px;
            padding: 8px;
            margin: 4px 0;
        }
        .talking-avatar {
            animation: talk 0.5s ease-in-out infinite alternate;
            transform-origin: center;
            filter: brightness(1.1);
        }
        @keyframes talk {
            0% { transform: scale(1) rotate(-1deg); }
            50% { transform: scale(1.05) rotate(0deg); }
            100% { transform: scale(1.02) rotate(1deg); }
        }
        .talking-avatar-large {
            animation: talk-large 0.4s ease-in-out infinite alternate;
            transform-origin: center;
            filter: brightness(1.1) contrast(1.1);
            box-shadow: 0 0 20px rgba(139, 92, 246, 0.3);
        }
        @keyframes talk-large {
            0% { transform: scale(1) rotate(-0.5deg); }
            50% { transform: scale(1.08) rotate(0deg); }
            100% { transform: scale(1.04) rotate(0.5deg); }
        }
        .mouth-animation {
            position: relative;
            overflow: visible;
        }
        .mouth-animation::after {
            content: '';
            position: absolute;
            bottom: 20%;
            left: 50%;
            width: 25px;
            height: 12px;
            background: rgba(255,255,255,0.2);
            border-radius: 50%;
            transform: translateX(-50%) scaleY(0);
            animation: mouth-move 0.3s ease-in-out infinite alternate;
            border: 2px solid rgba(139, 92, 246, 0.3);
        }
        @keyframes mouth-move {
            0% { transform: translateX(-50%) scaleY(0); }
            100% { transform: translateX(-50%) scaleY(1); }
        }
        .voice-generating {
            background: linear-gradient(45deg, #10b981, #34d399);
            color: white;
            padding: 8px 12px;
            border-radius: 20px;
            font-size: 12px;
            animation: pulse 1s infinite;
        }
        @keyframes pulse {
            0% { opacity: 1; }
            50% { opacity: 0.7; }
            100% { opacity: 1; }
        }
        .chat-collapsed {
            height: auto !important;
        }
        .avatar-speaking {
            position: relative;
        }
        .avatar-speaking::before {
            content: '';
            position: absolute;
            top: -5px;
            left: -5px;
            right: -5px;
            bottom: -5px;
            border: 3px solid #8b5cf6;
            border-radius: 50%;
            animation: speak-glow 0.5s ease-in-out infinite alternate;
        }
        @keyframes speak-glow {
            0% { opacity: 0.5; transform: scale(1); }
            100% { opacity: 1; transform: scale(1.1); }
        }
    </style>
</head>
<body>
    <div id="app">
        <!-- Header -->
        <header class="bg-white shadow-sm border-b border-gray-200">
            <div class="max-w-6xl mx-auto px-4 py-4">
                <div class="flex items-center justify-between">
                    <div class="flex items-center gap-3">
                        <svg class="w-8 h-8 text-purple-600" fill="currentColor" viewBox="0 0 24 24">
                            <path d="M12 21.35l-1.45-1.32C5.4 15.36 2 12.28 2 8.5 2 5.42 4.42 3 7.5 3c1.74 0 3.41.81 4.5 2.09C13.09 3.81 14.76 3 16.5 3 19.58 3 22 5.42 22 8.5c0 3.78-3.4 6.86-8.55 11.54L12 21.35z"/>
                        </svg>
                        <h1 class="text-2xl font-bold text-gray-800">Beyond the Grave</h1>
                    </div>
                    <nav class="flex gap-4">
                        <button onclick="showView('profiles')" id="profiles-btn" class="px-4 py-2 rounded-lg transition-colors bg-purple-600 text-white">
                            Profiles
                        </button>
                        <button onclick="showView('create')" id="create-btn" class="px-4 py-2 rounded-lg transition-colors text-gray-600 hover:bg-gray-100">
                            Create Profile
                        </button>
                    </nav>
                </div>
            </div>
        </header>

        <!-- Main Content -->
        <main class="max-w-6xl mx-auto px-4 py-8">
            <!-- Profiles View -->
            <div id="profiles-view">
                <h2 class="text-3xl font-bold text-gray-800 mb-8 text-center">Memorial Profiles</h2>
                <div id="profiles-container" class="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-6">
                    <!-- Profiles will be populated here -->
                </div>
                <div id="empty-state" class="text-center py-12">
                    <svg class="w-16 h-16 text-gray-300 mx-auto mb-4" fill="currentColor" viewBox="0 0 24 24">
                        <path d="M12 21.35l-1.45-1.32C5.4 15.36 2 12.28 2 8.5 2 5.42 4.42 3 7.5 3c1.74 0 3.41.81 4.5 2.09C13.09 3.81 14.76 3 16.5 3 19.58 3 22 5.42 22 8.5c0 3.78-3.4 6.86-8.55 11.54L12 21.35z"/>
                    </svg>
                    <p class="text-gray-500 text-lg mb-4">No profiles created yet.</p>
                    <button onclick="showView('create')" class="bg-purple-600 text-white px-6 py-3 rounded-lg font-semibold hover:bg-purple-700 transition-colors">
                        Create Your First Profile
                    </button>
                </div>
            </div>

            <!-- Create Profile View -->
            <div id="create-view" class="hidden">
                <h2 class="text-3xl font-bold text-gray-800 mb-8 text-center">Create Memorial Profile</h2>
                <div class="max-w-2xl mx-auto bg-white rounded-xl shadow-lg p-8">
                    <form id="profile-form" class="space-y-6">
                        <div>
                            <label class="block text-sm font-semibold text-gray-700 mb-2">Full Name</label>
                            <input type="text" id="name" class="w-full p-3 border border-gray-300 rounded-lg focus:ring-2 focus:ring-purple-500" placeholder="Enter their full name" required>
                        </div>
                        
                        <div>
                            <label class="block text-sm font-semibold text-gray-700 mb-2">Relationship</label>
                            <input type="text" id="relationship" class="w-full p-3 border border-gray-300 rounded-lg focus:ring-2 focus:ring-purple-500" placeholder="e.g., Mother, Father, Friend, Spouse" required>
                        </div>
                        
                        <div class="grid grid-cols-2 gap-4">
                            <div>
                                <label class="block text-sm font-semibold text-gray-700 mb-2">Date of Birth</label>
                                <input type="date" id="birth-date" class="w-full p-3 border border-gray-300 rounded-lg focus:ring-2 focus:ring-purple-500">
                            </div>
                            <div>
                                <label class="block text-sm font-semibold text-gray-700 mb-2">Date of Passing</label>
                                <input type="date" id="passing-date" class="w-full p-3 border border-gray-300 rounded-lg focus:ring-2 focus:ring-purple-500">
                            </div>
                        </div>

                        <div class="space-y-4 p-4 bg-blue-50 rounded-lg">
                            <h3 class="font-semibold text-gray-800">AI Personality</h3>
                            <div>
                                <label class="block text-sm font-semibold text-gray-700 mb-2">Personality Traits</label>
                                <input type="text" id="traits" class="w-full p-3 border border-gray-300 rounded-lg focus:ring-2 focus:ring-purple-500" placeholder="e.g., warm, funny, wise, caring">
                            </div>
                            <div>
                                <label class="block text-sm font-semibold text-gray-700 mb-2">Speech Patterns</label>
                                <input type="text" id="speech" class="w-full p-3 border border-gray-300 rounded-lg focus:ring-2 focus:ring-purple-500" placeholder="e.g., always said 'honey', used 'bless your heart'">
                            </div>
                            <div>
                                <label class="block text-sm font-semibold text-gray-700 mb-2">Core Values</label>
                                <input type="text" id="values" class="w-full p-3 border border-gray-300 rounded-lg focus:ring-2 focus:ring-purple-500" placeholder="e.g., family, honesty, hard work, kindness">
                            </div>
                        </div>

                        <div class="space-y-4 p-4 bg-green-50 rounded-lg">
                            <h3 class="font-semibold text-gray-800">Voice Model</h3>
                            <div>
                                <label class="block text-sm font-semibold text-gray-700 mb-2">Reference Audio (WAV format)</label>
                                <input type="file" id="voice-file" accept=".wav" class="w-full p-3 border border-gray-300 rounded-lg focus:ring-2 focus:ring-green-500">
                                <div class="text-xs text-gray-500 mt-1">3-10 seconds of clear speech for best results</div>
                            </div>
                        </div>

                        <div>
                            <label class="block text-sm font-semibold text-gray-700 mb-2">Profile Photo</label>
                            <input type="file" id="photo-file" accept="image/*" class="w-full p-3 border border-gray-300 rounded-lg focus:ring-2 focus:ring-purple-500" onchange="previewProfilePhoto(event)">
                            <div id="photo-preview" class="mt-3 hidden">
                                <img id="preview-img" class="w-24 h-24 rounded-full object-cover border-4 border-purple-100 mx-auto" alt="Profile preview">
                            </div>
                        </div>
                        
                        <button type="submit" class="w-full bg-purple-600 text-white py-3 rounded-lg font-semibold hover:bg-purple-700 transition-colors">
                            Create Memorial Profile
                        </button>
                    </form>
                </div>
            </div>
        </main>

        <!-- Floating Chat Widget -->
        <div id="floating-chat" class="floating-chat hidden">
            <div class="w-80 bg-white rounded-lg shadow-2xl border border-gray-200 flex flex-col">
                <!-- Large Talking Avatar Section -->
                <div id="avatar-section" class="bg-gradient-to-br from-purple-100 to-blue-100 p-6 rounded-t-lg text-center">
                    <div id="large-avatar" class="w-32 h-32 rounded-full mx-auto mb-4 border-4 border-purple-300 bg-white/20 flex items-center justify-center overflow-hidden shadow-lg">
                        <svg class="w-16 h-16 text-purple-400" fill="currentColor" viewBox="0 0 24 24">
                            <path d="M12 12c2.21 0 4-1.79 4-4s-1.79-4-4-4-4 1.79-4 4 1.79 4 4 4zm0 2c-2.67 0-8 1.34-8 4v2h16v-2c0-2.66-5.33-4-8-4z"/>
                        </svg>
                    </div>
                    <h3 id="large-chat-name" class="text-xl font-bold text-gray-800 mb-1">AI Assistant</h3>
                    <div class="flex items-center justify-center gap-2 mb-2">
                        <p class="text-sm text-gray-600">Powered by Claude AI</p>
                        <div id="large-voice-status" class="hidden text-xs bg-green-500 text-white px-2 py-0.5 rounded-full">
                            🎤 Voice Ready
                        </div>
                    </div>
                    <div id="large-talking-status" class="hidden text-sm bg-red-500 text-white px-3 py-1 rounded-full animate-pulse inline-block">
                        🗣️ Speaking...
                    </div>
                    <div id="voice-wave" class="hidden mt-2 flex justify-center gap-1">
                        <div class="w-1 h-4 bg-purple-500 rounded animate-bounce"></div>
                        <div class="w-1 h-6 bg-purple-400 rounded animate-bounce" style="animation-delay: 0.1s"></div>
                        <div class="w-1 h-3 bg-purple-500 rounded animate-bounce" style="animation-delay: 0.2s"></div>
                        <div class="w-1 h-5 bg-purple-400 rounded animate-bounce" style="animation-delay: 0.3s"></div>
                        <div class="w-1 h-4 bg-purple-500 rounded animate-bounce" style="animation-delay: 0.4s"></div>
                    </div>
                    
                    <!-- Collapse/Expand Button -->
                    <button id="collapse-btn" onclick="toggleChatCollapse()" class="mt-4 text-purple-600 hover:text-purple-800 text-sm font-medium flex items-center gap-1 mx-auto">
                        <span id="collapse-text">Hide Chat</span>
                        <svg id="collapse-icon" class="w-4 h-4 transform transition-transform" fill="currentColor" viewBox="0 0 24 24">
                            <path d="M7.41 8.59L12 13.17l4.59-4.58L18 10l-6 6-6-6 1.41-1.41z"/>
                        </svg>
                    </button>
                </div>

                <!-- Collapsible Chat Section -->
                <div id="chat-section" class="flex flex-col">
                    <!-- Chat Header -->
                    <div class="bg-gradient-to-r from-purple-600 to-blue-600 text-white p-3 flex items-center justify-between">
                        <div class="flex items-center gap-3">
                            <div id="chat-avatar" class="w-8 h-8 rounded-full border-2 border-white bg-white/20 flex items-center justify-center overflow-hidden">
                                <svg class="w-4 h-4" fill="currentColor" viewBox="0 0 24 24">
                                    <path d="M12 12c2.21 0 4-1.79 4-4s-1.79-4-4-4-4 1.79-4 4 1.79 4 4 4zm0 2c-2.67 0-8 1.34-8 4v2h16v-2c0-2.66-5.33-4-8-4z"/>
                                </svg>
                            </div>
                            <div>
                                <h3 id="chat-name" class="font-semibold text-sm">AI Assistant</h3>
                                <p class="text-xs text-purple-100">Chat Interface</p>
                            </div>
                        </div>
                        <button onclick="closeChat()" class="text-white hover:text-gray-200 transition-colors">
                            <svg class="w-5 h-5" fill="currentColor" viewBox="0 0 24 24">
                                <path d="M19 6.41L17.59 5 12 10.59 6.41 5 5 6.41 10.59 12 5 17.59 6.41 19 12 13.41 17.59 19 19 17.59 13.41 12z"/>
                            </svg>
                        </button>
                    </div>

                    <!-- Chat Messages -->
                    <div id="chat-messages" class="h-64 overflow-y-auto p-4 space-y-3 bg-gray-50 chat-messages" 
                         ondrop="handleDrop(event)" 
                         ondragover="handleDragOver(event)" 
                         ondragenter="handleDragEnter(event)"
                         ondragleave="handleDragLeave(event)">
                        <div class="text-center py-4">
                            <svg class="w-8 h-8 text-gray-300 mx-auto mb-2" fill="currentColor" viewBox="0 0 24 24">
                                <path d="M20 2H4c-1.1 0-2 .9-2 2v12c0 1.1.9 2 2 2h4l4 4 4-4h4c1.1 0 2-.9 2-2V4c0-1.1-.9-2-2-2z"/>
                            </svg>
                            <p class="text-gray-500 text-sm">Start a conversation!</p>
                            <p class="text-gray-400 text-xs">You can also drag & drop photos or documents here</p>
                        </div>
                    </div>

                    <!-- Chat Input -->
                    <div class="p-3 border-t border-gray-200 bg-white rounded-b-lg">
                        <div class="flex gap-2">
                            <input type="text" id="chat-input" class="flex-1 p-2 text-sm border border-gray-300 rounded-lg focus:ring-2 focus:ring-purple-500" placeholder="Type a message..." onkeypress="if(event.key==='Enter') sendMessage()">
                            <input type="file" id="file-input" accept="image/*,.pdf,.doc,.docx,.txt" style="display: none;" onchange="handleFileUpload(event)">
                            <button onclick="document.getElementById('file-input').click()" class="bg-gray-500 text-white p-2 rounded-lg hover:bg-gray-600 transition-colors" title="Upload file">
                                <svg class="w-4 h-4" fill="currentColor" viewBox="0 0 24 24">
                                    <path d="M14,2H6A2,2 0 0,0 4,4V20A2,2 0 0,0 6,22H18A2,2 0 0,0 20,20V8L14,2M18,20H6V4H13V9H18V20Z"/>
                                </svg>
                            </button>
                            <button onclick="sendMessage()" class="bg-purple-600 text-white p-2 rounded-lg hover:bg-purple-700 transition-colors">
                                <svg class="w-4 h-4" fill="currentColor" viewBox="0 0 24 24">
                                    <path d="M2.01 21L23 12 2.01 3 2 10l15 2-15 2z"/>
                                </svg>
                            </button>
                        </div>
                        <div id="upload-status" class="text-xs text-gray-500 mt-1 hidden">
                            Processing file...
                        </div>
                    </div>
                </div>
            </div>
        </div>

        <!-- Floating Chat Button -->
        <button id="chat-button" onclick="openChat()" class="floating-chat bg-gradient-to-r from-purple-600 to-blue-600 text-white p-4 rounded-full shadow-lg hover:shadow-xl transition-all hidden">
            <svg class="w-6 h-6" fill="currentColor" viewBox="0 0 24 24">
                <path d="M20 2H4c-1.1 0-2 .9-2 2v12c0 1.1.9 2 2 2h4l4 4 4-4h4c1.1 0 2-.9 2-2V4c0-1.1-.9-2-2-2z"/>
            </svg>
        </button>
    </div>

    <script>
        let profiles = [];
        let activeProfile = null;
        let chatMessages = [];
        let isTyping = false;

        // Local Storage functions
        function saveToLocalStorage() {
            try {
                localStorage.setItem('memorialProfiles', JSON.stringify(profiles));
                console.log('Data saved to local storage');
            } catch (error) {
                console.error('Failed to save to local storage:', error);
            }
        }

        function loadFromLocalStorage() {
            try {
                const saved = localStorage.getItem('memorialProfiles');
                if (saved) {
                    profiles = JSON.parse(saved);
                    console.log('Data loaded from local storage:', profiles.length + ' profiles');
                    renderProfiles();
                }
            } catch (error) {
                console.error('Failed to load from local storage:', error);
                profiles = [];
            }
        }

        // Image handling
        function previewProfilePhoto(event) {
            const file = event.target.files[0];
            if (file) {
                const reader = new FileReader();
                reader.onload = function(e) {
                    document.getElementById('preview-img').src = e.target.result;
                    document.getElementById('photo-preview').classList.remove('hidden');
                };
                reader.readAsDataURL(file);
            }
        }

        function convertFileToBase64(file) {
            return new Promise((resolve, reject) => {
                const reader = new FileReader();
                reader.onload = () => resolve(reader.result);
                reader.onerror = reject;
                reader.readAsDataURL(file);
            });
        }

        // View management
        function showView(view) {
            document.getElementById('profiles-view').classList.toggle('hidden', view !== 'profiles');
            document.getElementById('create-view').classList.toggle('hidden', view !== 'create');
            
            document.getElementById('profiles-btn').className = view === 'profiles' ? 
                'px-4 py-2 rounded-lg transition-colors bg-purple-600 text-white' : 
                'px-4 py-2 rounded-lg transition-colors text-gray-600 hover:bg-gray-100';
            
            document.getElementById('create-btn').className = view === 'create' ? 
                'px-4 py-2 rounded-lg transition-colors bg-purple-600 text-white' : 
                'px-4 py-2 rounded-lg transition-colors text-gray-600 hover:bg-gray-100';
        }

        // Profile management
        async function createProfile() {
            const name = document.getElementById('name').value;
            const relationship = document.getElementById('relationship').value;
            const birthDate = document.getElementById('birth-date').value;
            const passingDate = document.getElementById('passing-date').value;
            const traits = document.getElementById('traits').value;
            const speech = document.getElementById('speech').value;
            const values = document.getElementById('values').value;
            const photoFile = document.getElementById('photo-file').files[0];
            const voiceFile = document.getElementById('voice-file').files[0];

            if (!name || !relationship) {
                alert('Please fill in name and relationship');
                return;
            }

            // Convert photo to base64 for storage
            let photoData = null;
            if (photoFile) {
                try {
                    photoData = await convertFileToBase64(photoFile);
                } catch (error) {
                    console.error('Error converting photo:', error);
                }
            }

            // Convert voice file to base64 for storage
            let voiceData = null;
            if (voiceFile) {
                try {
                    voiceData = await convertFileToBase64(voiceFile);
                } catch (error) {
                    console.error('Error converting voice file:', error);
                }
            }

            const profile = {
                id: Date.now(),
                name: name,
                relationship: relationship,
                dateOfBirth: birthDate,
                dateOfPassing: passingDate,
                photo: photoData,
                voiceModel: {
                    trained: voiceFile ? true : false,
                    referenceAudio: voiceData,
                    fileName: voiceFile ? voiceFile.name : null
                },
                personality: {
                    traits: traits.split(',').map(t => t.trim()).filter(t => t),
                    speechPatterns: speech.split(',').map(t => t.trim()).filter(t => t),
                    values: values.split(',').map(t => t.trim()).filter(t => t)
                },
                memories: [],
                knowledgeBase: {
                    familyMembers: [],
                    places: [],
                    documents: []
                }
            };

            profiles.push(profile);
            saveToLocalStorage(); // Save to local storage
            renderProfiles();
            document.getElementById('profile-form').reset();
            document.getElementById('photo-preview').classList.add('hidden');
            showView('profiles');
        }

        function renderProfiles() {
            const container = document.getElementById('profiles-container');
            const emptyState = document.getElementById('empty-state');
            const chatButton = document.getElementById('chat-button');

            if (profiles.length === 0) {
                container.innerHTML = '';
                emptyState.classList.remove('hidden');
                chatButton.classList.add('hidden');
                return;
            }

            emptyState.classList.add('hidden');
            chatButton.classList.remove('hidden');

            container.innerHTML = profiles.map(profile => `
                <div class="bg-white rounded-xl shadow-lg p-6 hover:shadow-xl transition-all duration-300 border border-gray-100">
                    <div class="text-center">
                        ${profile.photo ? `
                            <img src="${profile.photo}" alt="${profile.name}" class="w-24 h-24 rounded-full mx-auto mb-4 border-4 border-purple-100 object-cover">
                        ` : `
                            <div class="w-24 h-24 rounded-full mx-auto mb-4 border-4 border-purple-100 bg-gray-200 flex items-center justify-center">
                                <svg class="w-8 h-8 text-gray-400" fill="currentColor" viewBox="0 0 24 24">
                                    <path d="M12 12c2.21 0 4-1.79 4-4s-1.79-4-4-4-4 1.79-4 4 1.79 4 4 4zm0 2c-2.67 0-8 1.34-8 4v2h16v-2c0-2.66-5.33-4-8-4z"/>
                                </svg>
                            </div>
                        `}
                        <h3 class="text-xl font-semibold text-gray-800 mb-2">${profile.name}</h3>
                        <p class="text-purple-600 font-medium mb-2">${profile.relationship}</p>
                        <div class="text-sm text-gray-500 space-y-1">
                            <p>${profile.dateOfBirth} - ${profile.dateOfPassing}</p>
                            <p class="flex items-center justify-center gap-1">
                                <svg class="w-4 h-4 text-red-400" fill="currentColor" viewBox="0 0 24 24">
                                    <path d="M12 21.35l-1.45-1.32C5.4 15.36 2 12.28 2 8.5 2 5.42 4.42 3 7.5 3c1.74 0 3.41.81 4.5 2.09C13.09 3.81 14.76 3 16.5 3 19.58 3 22 5.42 22 8.5c0 3.78-3.4 6.86-8.55 11.54L12 21.35z"/>
                                </svg>
                                ${profile.memories.length} memories
                            </p>
                            ${profile.voiceModel.trained ? `
                                <div class="flex items-center justify-center gap-1 text-green-600">
                                    <svg class="w-3 h-3" fill="currentColor" viewBox="0 0 24 24">
                                        <path d="M12 1L21 6v6c0 5.55-3.84 10.74-9 12-5.16-1.26-9-6.45-9-12V6l9-5z"/>
                                    </svg>
                                    Voice Ready
                                </div>
                            ` : ''}
                        </div>
                        <div class="mt-4 space-y-2">
                            <button onclick="startChat(${profile.id})" class="w-full bg-green-500 text-white px-4 py-2 rounded-lg text-sm font-semibold hover:bg-green-600 transition-colors flex items-center justify-center gap-2">
                                <svg class="w-4 h-4" fill="currentColor" viewBox="0 0 24 24">
                                    <path d="M20 2H4c-1.1 0-2 .9-2 2v12c0 1.1.9 2 2 2h4l4 4 4-4h4c1.1 0 2-.9 2-2V4c0-1.1-.9-2-2-2z"/>
                                </svg>
                                Quick Chat
                            </button>
                            <button onclick="deleteProfile(${profile.id})" class="w-full bg-red-500 text-white px-4 py-1 rounded text-xs hover:bg-red-600 transition-colors">
                                Delete Profile
                            </button>
                        </div>
                    </div>
                </div>
            `).join('');
        }

        function deleteProfile(profileId) {
            if (confirm('Are you sure you want to delete this profile? This cannot be undone.')) {
                profiles = profiles.filter(p => p.id !== profileId);
                saveToLocalStorage();
                renderProfiles();
                
                // Close chat if active profile was deleted
                if (activeProfile && activeProfile.id === profileId) {
                    activeProfile = null;
                    closeChat();
                }
            }
        }

        // Chat functionality with persistence
        function startChat(profileId) {
            activeProfile = profiles.find(p => p.id === profileId);
            if (activeProfile) {
                document.getElementById('chat-name').textContent = activeProfile.name;
                
                // Load chat history from local storage
                const chatKey = `chat_${profileId}`;
                const savedChat = localStorage.getItem(chatKey);
                chatMessages = savedChat ? JSON.parse(savedChat) : [];
                
                renderChatMessages();
                openChat();
            }
        }

        // Chat functionality with persistence
        function startChat(profileId) {
            activeProfile = profiles.find(p => p.id === profileId);
            if (activeProfile) {
                document.getElementById('chat-name').textContent = activeProfile.name;
                
                // Update chat avatar with profile photo
                const chatAvatar = document.getElementById('chat-avatar');
                if (activeProfile.photo) {
                    chatAvatar.innerHTML = `<img src="${activeProfile.photo}" alt="${activeProfile.name}" class="w-full h-full rounded-full object-cover">`;
                } else {
                    chatAvatar.innerHTML = `<svg class="w-4 h-4" fill="currentColor" viewBox="0 0 24 24"><path d="M12 12c2.21 0 4-1.79 4-4s-1.79-4-4-4-4 1.79-4 4 1.79 4 4 4zm0 2c-2.67 0-8 1.34-8 4v2h16v-2c0-2.66-5.33-4-8-4z"/></svg>`;
                }
                
                // Show voice status if available
                const voiceStatus = document.getElementById('voice-status');
                if (activeProfile.voiceModel && activeProfile.voiceModel.trained) {
                    voiceStatus.classList.remove('hidden');
                } else {
                    voiceStatus.classList.add('hidden');
                }
                
                // Load chat history from local storage
                const chatKey = `chat_${profileId}`;
                const savedChat = localStorage.getItem(chatKey);
                chatMessages = savedChat ? JSON.parse(savedChat) : [];
                
                renderChatMessages();
                openChat();
            }
        }

        function startTalkingAnimation() {
            const avatar = document.getElementById('chat-avatar');
            const img = avatar.querySelector('img');
            const talkingStatus = document.getElementById('talking-status');
            
            if (img) {
                img.classList.add('talking-avatar', 'mouth-animation');
                console.log('Started talking animation');
            }
            
            // Show speaking indicator
            if (talkingStatus) {
                talkingStatus.classList.remove('hidden');
            }
        }

        function stopTalkingAnimation() {
            const avatar = document.getElementById('chat-avatar');
            const img = avatar.querySelector('img');
            const talkingStatus = document.getElementById('talking-status');
            
            if (img) {
                img.classList.remove('talking-avatar', 'mouth-animation');
                console.log('Stopped talking animation');
            }
            
            // Hide speaking indicator
            if (talkingStatus) {
                talkingStatus.classList.add('hidden');
            }
        }

        function deleteProfile(profileId) {
            if (confirm('Are you sure you want to delete this profile? This cannot be undone.')) {
                profiles = profiles.filter(p => p.id !== profileId);
                saveToLocalStorage();
                renderProfiles();
                
                // Close chat if active profile was deleted
                if (activeProfile && activeProfile.id === profileId) {
                    activeProfile = null;
                    closeChat();
                }
            }
        }

        // Test animation function (you can call this in console)
        function testTalkingAnimation() {
            console.log('Testing talking animation...');
            startTalkingAnimation();
            setTimeout(() => {
                stopTalkingAnimation();
            }, 5000);
        }

        async function generateVoiceResponse(text, profile) {
            if (!profile.voiceModel || !profile.voiceModel.trained || !profile.voiceModel.referenceAudio) {
                return null;
            }

            try {
                // Show voice generation indicator
                showVoiceGenerationIndicator();

                // Convert base64 back to file for upload
                const base64Data = profile.voiceModel.referenceAudio.split(',')[1];
                const byteCharacters = atob(base64Data);
                const byteNumbers = new Array(byteCharacters.length);
                for (let i = 0; i < byteCharacters.length; i++) {
                    byteNumbers[i] = byteCharacters.charCodeAt(i);
                }
                const byteArray = new Uint8Array(byteNumbers);
                const audioBlob = new Blob([byteArray], { type: 'audio/wav' });
                const audioFile = new File([audioBlob], profile.voiceModel.fileName || 'voice.wav', { type: 'audio/wav' });

                const formData = new FormData();
                formData.append('audio_file', audioFile);
                formData.append('text_content', text);

                const response = await fetch('/upload', {
                    method: 'POST',
                    body: formData
                });

                if (response.ok) {
                    const result = await response.json();
                    const jobId = result.job_id;
                    
                    // Poll for completion
                    return pollVoiceGeneration(jobId);
                }
            } catch (error) {
                console.error('Voice generation error:', error);
            }
            
            hideVoiceGenerationIndicator();
            return null;
        }

        async function pollVoiceGeneration(jobId) {
            return new Promise((resolve) => {
                const pollInterval = setInterval(async () => {
                    try {
                        const response = await fetch(`/api/job/${jobId}/status`);
                        const status = await response.json();
                        
                        if (status.status === 'completed') {
                            clearInterval(pollInterval);
                            hideVoiceGenerationIndicator();
                            
                            // Play the generated audio
                            playGeneratedAudio(jobId);
                            resolve(jobId);
                        } else if (status.status === 'error') {
                            clearInterval(pollInterval);
                            hideVoiceGenerationIndicator();
                            resolve(null);
                        }
                    } catch (error) {
                        console.error('Polling error:', error);
                        clearInterval(pollInterval);
                        hideVoiceGenerationIndicator();
                        resolve(null);
                    }
                }, 2000);
                
                // Timeout after 2 minutes
                setTimeout(() => {
                    clearInterval(pollInterval);
                    hideVoiceGenerationIndicator();
                    resolve(null);
                }, 120000);
            });
        }

        function playGeneratedAudio(jobId) {
            const audio = new Audio(`/download/${jobId}`);
            
            // Start talking animation when audio starts
            audio.addEventListener('play', () => {
                startTalkingAnimation();
            });
            
            // Stop talking animation when audio ends
            audio.addEventListener('ended', () => {
                stopTalkingAnimation();
            });
            
            // Stop animation if audio is paused
            audio.addEventListener('pause', () => {
                stopTalkingAnimation();
            });
            
            audio.play().catch(error => {
                console.error('Audio playback error:', error);
                stopTalkingAnimation();
            });
        }

        function showVoiceGenerationIndicator() {
            const container = document.getElementById('chat-messages');
            const indicator = document.createElement('div');
            indicator.id = 'voice-indicator';
            indicator.className = 'text-center py-2';
            indicator.innerHTML = `
                <div class="voice-generating inline-flex items-center gap-2">
                    <svg class="w-4 h-4 animate-spin" fill="currentColor" viewBox="0 0 24 24">
                        <path d="M12 1L21 6v6c0 5.55-3.84 10.74-9 12-5.16-1.26-9-6.45-9-12V6l9-5z"/>
                    </svg>
                    Generating voice response...
                </div>
            `;
            container.appendChild(indicator);
            container.scrollTop = container.scrollHeight;
        }

        function hideVoiceGenerationIndicator() {
            const indicator = document.getElementById('voice-indicator');
            if (indicator) indicator.remove();
        }
        function startChat(profileId) {
            activeProfile = profiles.find(p => p.id === profileId);
            if (activeProfile) {
                document.getElementById('chat-name').textContent = activeProfile.name;
                chatMessages = [];
                renderChatMessages();
                openChat();
            }
        }

        function openChat() {
            if (!activeProfile && profiles.length > 0) {
                activeProfile = profiles[0];
                document.getElementById('chat-name').textContent = activeProfile.name;
            }
            document.getElementById('floating-chat').classList.remove('hidden');
            document.getElementById('chat-button').classList.add('hidden');
        }

        function closeChat() {
            document.getElementById('floating-chat').classList.add('hidden');
            document.getElementById('chat-button').classList.remove('hidden');
        }

        // Drag and Drop functionality
        function handleDragOver(e) {
            e.preventDefault();
            e.dataTransfer.dropEffect = 'copy';
        }

        function handleDragEnter(e) {
            e.preventDefault();
            document.getElementById('chat-messages').classList.add('drag-over');
        }

        function handleDragLeave(e) {
            e.preventDefault();
            if (!e.currentTarget.contains(e.relatedTarget)) {
                document.getElementById('chat-messages').classList.remove('drag-over');
            }
        }

        function handleDrop(e) {
            e.preventDefault();
            document.getElementById('chat-messages').classList.remove('drag-over');
            
            const files = Array.from(e.dataTransfer.files);
            files.forEach(file => processDroppedFile(file));
        }

        function handleFileUpload(e) {
            const files = Array.from(e.target.files);
            files.forEach(file => processDroppedFile(file));
        }

        async function processDroppedFile(file) {
            if (!activeProfile) return;
            
            const fileType = file.type;
            const fileName = file.name;
            
            // Add file message to chat
            const fileMessage = {
                id: Date.now(),
                sender: 'user',
                message: `📎 Uploaded: ${fileName}`,
                timestamp: new Date().toISOString(),
                isFile: true,
                fileType: fileType
            };
            
            chatMessages.push(fileMessage);
            renderChatMessages();
            
            // Show processing indicator
            showProcessingIndicator(fileType.startsWith('image/') ? 'photo' : 'document');
            
            try {
                const formData = new FormData();
                
                if (fileType.startsWith('image/')) {
                    // Process as photo
                    formData.append('photo', file);
                    formData.append('context', JSON.stringify({
                        profileName: activeProfile.name,
                        familyMembers: activeProfile.knowledgeBase.familyMembers || [],
                        places: activeProfile.knowledgeBase.places || []
                    }));
                    
                    const response = await fetch('/api/analyze-photo', {
                        method: 'POST',
                        body: formData
                    });
                    
                    const result = await response.json();
                    
                    // Add AI analysis response
                    chatMessages.push({
                        id: Date.now() + 1,
                        sender: 'ai',
                        message: `Looking at this photo: ${result.description}`,
                        timestamp: new Date().toISOString(),
                        isAnalysis: true
                    });
                    
                } else {
                    // Process as document
                    formData.append('document', file);
                    
                    const response = await fetch('/api/process-document', {
                        method: 'POST',
                        body: formData
                    });
                    
                    const result = await response.json();
                    
                    // Add AI analysis response
                    chatMessages.push({
                        id: Date.now() + 1,
                        sender: 'ai',
                        message: `I've read your document: ${result.summary || result.analysis}`,
                        timestamp: new Date().toISOString(),
                        isAnalysis: true
                    });
                    
                    // Store document in profile knowledge base
                    if (!activeProfile.knowledgeBase.documents) {
                        activeProfile.knowledgeBase.documents = [];
                    }
                    activeProfile.knowledgeBase.documents.push({
                        title: fileName,
                        content: result.extractedText,
                        summary: result.summary
                    });
                    
                    // Update profile in profiles array and save
                    const profileIndex = profiles.findIndex(p => p.id === activeProfile.id);
                    if (profileIndex !== -1) {
                        profiles[profileIndex] = activeProfile;
                        saveToLocalStorage();
                    }
                }
                
            } catch (error) {
                console.error('File processing error:', error);
                chatMessages.push({
                    id: Date.now() + 1,
                    sender: 'ai',
                    message: `I see you've shared ${fileName} with me. Thank you for adding to our memories together.`,
                    timestamp: new Date().toISOString()
                });
            }
            
            hideProcessingIndicator();
            saveChatToLocalStorage(); // Save chat with file uploads
            renderChatMessages();
        }

        function showProcessingIndicator(type) {
            const container = document.getElementById('chat-messages');
            const indicator = document.createElement('div');
            indicator.id = 'processing-indicator';
            indicator.className = 'ai-analyzing text-center text-sm';
            indicator.innerHTML = `
                <div class="flex items-center justify-center gap-2">
                    <div class="w-2 h-2 bg-yellow-500 rounded-full animate-bounce"></div>
                    <div class="w-2 h-2 bg-yellow-500 rounded-full animate-bounce" style="animation-delay: 0.1s"></div>
                    <div class="w-2 h-2 bg-yellow-500 rounded-full animate-bounce" style="animation-delay: 0.2s"></div>
                    <span class="ml-2">Analyzing ${type}...</span>
                </div>
            `;
            container.appendChild(indicator);
            container.scrollTop = container.scrollHeight;
        }

        function hideProcessingIndicator() {
            const indicator = document.getElementById('processing-indicator');
            if (indicator) indicator.remove();
        }

        function renderChatMessages() {
            const container = document.getElementById('chat-messages');
            
            if (chatMessages.length === 0) {
                container.innerHTML = `
                    <div class="text-center py-4">
                        <svg class="w-8 h-8 text-gray-300 mx-auto mb-2" fill="currentColor" viewBox="0 0 24 24">
                            <path d="M20 2H4c-1.1 0-2 .9-2 2v12c0 1.1.9 2 2 2h4l4 4 4-4h4c1.1 0 2-.9 2-2V4c0-1.1-.9-2-2-2z"/>
                        </svg>
                        <p class="text-gray-500 text-sm">Hi! I'm ${activeProfile ? activeProfile.name : 'here'}.</p>
                        <p class="text-gray-400 text-xs">Ask me anything or drag & drop photos/documents!</p>
                    </div>
                `;
                return;
            }

            container.innerHTML = chatMessages.map(message => {
                let messageClass = message.sender === 'user' ? 'bg-purple-600 text-white' : 'bg-white text-gray-800 border border-gray-200';
                
                if (message.isFile) {
                    messageClass = 'file-message';
                } else if (message.isAnalysis) {
                    messageClass = 'bg-blue-50 text-blue-800 border border-blue-200';
                }
                
                return `
                    <div class="flex ${message.sender === 'user' ? 'justify-end' : 'justify-start'}">
                        <div class="max-w-xs px-3 py-2 rounded-lg text-sm ${messageClass}">
                            ${message.sender === 'ai' && !message.isFile ? `
                                <div class="flex items-center gap-2 mb-1">
                                    ${activeProfile && activeProfile.photo ? `
                                        <img src="${activeProfile.photo}" alt="${activeProfile.name}" class="w-4 h-4 rounded-full object-cover border border-purple-200">
                                    ` : ''}
                                    <span class="text-xs font-semibold ${message.isAnalysis ? 'text-blue-600' : 'text-purple-600'}">${activeProfile.name}</span>
                                    ${message.isAnalysis ? '<span class="text-xs bg-blue-100 text-blue-600 px-1 rounded">Analysis</span>' : ''}
                                    ${activeProfile.voiceModel && activeProfile.voiceModel.trained ? `
                                        <button onclick="replayVoice('${message.id}')" class="text-xs bg-green-100 text-green-600 px-1 rounded hover:bg-green-200" title="Replay voice">
                                            🔊
                                        </button>
                                    ` : ''}
                                </div>
                            ` : ''}
                            <p>${message.message}</p>
                            <p class="text-xs mt-1 ${message.sender === 'user' || message.isFile ? 'text-purple-200' : 'text-gray-400'}">
                                ${new Date(message.timestamp).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })}
                            </p>
                        </div>
                    </div>
                `;
            }).join('');
            
            container.scrollTop = container.scrollHeight;
        }

        function replayVoice(messageId) {
            const message = chatMessages.find(m => m.id == messageId);
            if (message && activeProfile.voiceModel && activeProfile.voiceModel.trained) {
                generateVoiceResponse(message.message, activeProfile);
            }
        }

        function saveChatToLocalStorage() {
            if (activeProfile) {
                const chatKey = `chat_${activeProfile.id}`;
                localStorage.setItem(chatKey, JSON.stringify(chatMessages));
            }
        }

        async function sendMessage() {
            const input = document.getElementById('chat-input');
            const message = input.value.trim();
            
            if (!message || !activeProfile || isTyping) return;
            
            // Add user message
            chatMessages.push({
                id: Date.now(),
                sender: 'user',
                message: message,
                timestamp: new Date().toISOString()
            });
            
            input.value = '';
            saveChatToLocalStorage(); // Save chat after each message
            renderChatMessages();
            
            // Show typing indicator
            isTyping = true;
            showTypingIndicator();
            
            try {
                // Call Claude API
                const response = await fetch('/api/claude-chat', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({
                        message: message,
                        systemPrompt: `You are ${activeProfile.name}, a ${activeProfile.relationship} who has passed away but can communicate through this memorial app. 

                        PERSONALITY:
                        - Traits: ${activeProfile.personality.traits.join(', ') || 'loving, caring'}
                        - Speech patterns: ${activeProfile.personality.speechPatterns.join(', ') || 'warm and gentle'}
                        - Values: ${activeProfile.personality.values.join(', ') || 'family, love, kindness'}

                        KNOWLEDGE FROM UPLOADED CONTENT:
                        ${activeProfile.knowledgeBase.documents ? activeProfile.knowledgeBase.documents.map(d => `Document "${d.title}": ${d.summary}`).join('. ') : ''}

                        Respond naturally as ${activeProfile.name} would, being warm and caring. Keep responses conversational and heartfelt. Reference uploaded photos and documents when relevant.`,
                        conversationHistory: chatMessages
                    })
                });

                const data = await response.json();
                
                // Add AI response
                chatMessages.push({
                    id: Date.now() + 1,
                    sender: 'ai',
                    message: data.response || "I'm here with you, always. Tell me what's on your heart.",
                    timestamp: new Date().toISOString()
                });
                
                // Generate voice response if voice model is available
                if (activeProfile.voiceModel && activeProfile.voiceModel.trained) {
                    generateVoiceResponse(data.response || "I'm here with you, always.", activeProfile);
                }
                
            } catch (error) {
                console.error('Chat error:', error);
                const fallbackMessage = "I'm here with you, always. Tell me what's on your heart.";
                chatMessages.push({
                    id: Date.now() + 1,
                    sender: 'ai',
                    message: fallbackMessage,
                    timestamp: new Date().toISOString()
                });
                
                // Generate voice for fallback message too
                if (activeProfile.voiceModel && activeProfile.voiceModel.trained) {
                    generateVoiceResponse(fallbackMessage, activeProfile);
                }
            }
            
            isTyping = false;
            saveChatToLocalStorage(); // Save chat after AI response
            renderChatMessages();
        }

        function showTypingIndicator() {
            const container = document.getElementById('chat-messages');
            const typingDiv = document.createElement('div');
            typingDiv.id = 'typing-indicator';
            typingDiv.className = 'flex justify-start';
            typingDiv.innerHTML = `
                <div class="bg-white text-gray-800 border border-gray-200 px-3 py-2 rounded-lg">
                    <div class="flex items-center gap-2 mb-1">
                        <span class="text-xs font-semibold text-purple-600">${activeProfile.name}</span>
                    </div>
                    <div class="flex space-x-1">
                        <div class="w-1.5 h-1.5 bg-gray-400 rounded-full animate-bounce"></div>
                        <div class="w-1.5 h-1.5 bg-gray-400 rounded-full animate-bounce" style="animation-delay: 0.1s"></div>
                        <div class="w-1.5 h-1.5 bg-gray-400 rounded-full animate-bounce" style="animation-delay: 0.2s"></div>
                    </div>
                </div>
            `;
            container.appendChild(typingDiv);
            container.scrollTop = container.scrollHeight;
            
            setTimeout(() => {
                const indicator = document.getElementById('typing-indicator');
                if (indicator) indicator.remove();
            }, 3000);
        }

        // Initialize
        document.addEventListener('DOMContentLoaded', function() {
            loadFromLocalStorage(); // Load saved data on startup
            renderProfiles();
        });

        // Form submission
        document.getElementById('profile-form').addEventListener('submit', function(e) {
            e.preventDefault();
            createProfile();
        });

        // Load data when page loads
        loadFromLocalStorage();
    </script>
</body>
</html>
'''

# Routes
@app.route('/')
def index():
    """Serve the main app"""
    return render_template_string(HTML_TEMPLATE)

@app.route('/api/claude-chat', methods=['POST'])
def claude_chat():
    try:
        data = request.get_json()
        message = data.get('message', '')
        system_prompt = data.get('systemPrompt', '')
        conversation_history = data.get('conversationHistory', [])
        
        messages = []
        for msg in conversation_history[-10:]:  # Keep last 10 messages for context
            role = 'user' if msg['sender'] == 'user' else 'assistant'
            messages.append({'role': role, 'content': msg['message']})
        
        messages.append({'role': 'user', 'content': message})
        
        response = client.messages.create(
            model="claude-3-sonnet-20240229",
            max_tokens=1000,
            system=system_prompt,
            messages=messages
        )
        
        return jsonify({'response': response.content[0].text})
        
    except Exception as e:
        print(f"Claude API Error: {e}")
        return jsonify({'response': "I'm here with you, always. Tell me what's on your heart."}), 200

@app.route('/api/analyze-photo', methods=['POST'])
def analyze_photo():
    try:
        if 'photo' not in request.files:
            return jsonify({'error': 'No photo uploaded'}), 400
        
        photo_file = request.files['photo']
        context = json.loads(request.form.get('context', '{}'))
        
        filename = secure_filename(photo_file.filename)
        file_path = os.path.join(PHOTOS_FOLDER, filename)
        photo_file.save(file_path)
        
        base64_image = encode_image_to_base64(file_path)
        mime_type = get_image_mime_type(file_path)
        
        prompt = f"Analyze this photo warmly and personally as {context.get('profileName', 'someone special')} would describe their own family photo. Focus on the people, emotions, and memories it represents."
        
        response = client.messages.create(
            model="claude-3-sonnet-20240229",
            max_tokens=500,
            messages=[{
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image", "source": {"type": "base64", "media_type": mime_type, "data": base64_image}}
                ]
            }]
        )
        
        os.remove(file_path)
        
        return jsonify({
            'description': response.content[0].text,
            'faces': [], 'places': [], 'emotions': ['warm', 'nostalgic']
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/process-document', methods=['POST'])
def process_document():
    try:
        if 'document' not in request.files:
            return jsonify({'error': 'No document uploaded'}), 400
        
        document_file = request.files['document']
        filename = secure_filename(document_file.filename)
        file_path = os.path.join(DOCUMENTS_FOLDER, filename)
        document_file.save(file_path)
        
        extracted_text = extract_text_from_file(file_path)
        
        analysis_prompt = f"""Analyze this document and provide:
        1. A brief summary
        2. The emotional tone
        3. Key themes mentioned
        
        Document content: {extracted_text[:2000]}"""
        
        response = client.messages.create(
            model="claude-3-sonnet-20240229",
            max_tokens=500,
            messages=[{"role": "user", "content": analysis_prompt}]
        )
        
        os.remove(file_path)
        
        return jsonify({
            'extractedText': extracted_text,
            'summary': response.content[0].text.split('\n')[0],
            'analysis': response.content[0].text
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/upload', methods=['POST'])
def upload_files():
    """Voice cloning upload endpoint"""
    if 'audio_file' not in request.files:
        return jsonify({'error': 'No audio file provided'}), 400
    
    audio_file = request.files['audio_file']
    text_content = request.form.get('text_content', '').strip()
    
    if not text_content:
        return jsonify({'error': 'No text content provided'}), 400
    
    try:
        audio_filename = secure_filename(audio_file.filename)
        audio_path = os.path.join(UPLOAD_FOLDER, audio_filename)
        audio_file.save(audio_path)
        
        job_id = str(uuid.uuid4())
        
        active_jobs[job_id] = {
            'status': 'queued',
            'progress': 0,
            'created_at': datetime.now().isoformat(),
            'text_length': len(text_content),
            'audio_file': audio_filename
        }
        
        # Start voice cloning in background
        thread = threading.Thread(target=generate_voice_clone, args=(job_id, audio_path, text_content))
        thread.daemon = True
        thread.start()
        
        return jsonify({'job_id': job_id, 'status': 'queued'})
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/job/<job_id>/status')
def api_job_status(job_id):
    if job_id not in active_jobs:
        return jsonify({'error': 'Job not found'}), 404
    return jsonify(active_jobs[job_id])

@app.route('/download/<job_id>')
def download_file(job_id):
    if job_id not in active_jobs or active_jobs[job_id]['status'] != 'completed':
        return jsonify({'error': 'File not ready'}), 400
    
    output_file = active_jobs[job_id]['output_file']
    output_path = os.path.join(OUTPUT_FOLDER, output_file)
    
    if not os.path.exists(output_path):
        return jsonify({'error': 'File not found'}), 404
    
    return send_file(output_path, as_attachment=True, download_name=f"voice_clone_{job_id}.wav")

@app.route('/api/health')
def health():
    return jsonify({'status': 'ok', 'claude_ai': 'connected', 'voice_cloning': 'available'})

if __name__ == '__main__':
    print("🤖 Starting Beyond the Grave - Complete Memorial App")
    print("🌐 Open your browser to: http://localhost:5000")
    print("💬 Chatbot powered by Claude AI")
    print("🎤 Voice cloning with XTTS")
    print("📸 Photo analysis enabled")
    print("📄 Document processing enabled")
    
    app.run(debug=True, host='0.0.0.0', port=5000)
