from flask import Flask, request, render_template, jsonify, url_for, send_file
import os
import subprocess
import uuid
from werkzeug.utils import secure_filename
from PIL import Image
import cv2
import numpy as np
import threading
import time
import json

app = Flask(__name__)
app.config['SECRET_KEY'] = 'your-secret-key-here'
app.config['UPLOAD_FOLDER'] = 'static/uploads'
app.config['RESULTS_FOLDER'] = 'static/results'
app.config['DRIVING_VIDEOS_FOLDER'] = 'static/driving_videos'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024

# Create necessary directories
for folder in [app.config['UPLOAD_FOLDER'], app.config['RESULTS_FOLDER'], app.config['DRIVING_VIDEOS_FOLDER']]:
    os.makedirs(folder, exist_ok=True)

# First Order Model paths (adjust these to your setup)
FOM_PATH = '/path/to/first-order-model'  # Update this path
CHECKPOINT_PATH = os.path.join(FOM_PATH, 'checkpoints/vox-cpk.pth.tar')
CONFIG_PATH = os.path.join(FOM_PATH, 'config/vox-256.yaml')

# Store animation job status
animation_jobs = {}

ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif'}

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def create_driving_video_from_text(text, duration=5):
    """
    Create a simple driving video for talking animation
    In practice, you might want pre-recorded talking videos or generate them dynamically
    """
    # For now, return path to a default talking video
    # You can replace this with actual video generation based on text
    default_videos = {
        'default': 'default_talking.mp4',
        'happy': 'happy_talking.mp4',
        'serious': 'serious_talking.mp4'
    }
    
    # Copy a default driving video (you'll need to provide these)
    return os.path.join(app.config['DRIVING_VIDEOS_FOLDER'], 'default_talking.mp4')

def run_first_order_model(source_image, driving_video, output_path, job_id):
    """
    Run First Order Motion Model animation
    """
    try:
        animation_jobs[job_id]['status'] = 'processing'
        animation_jobs[job_id]['progress'] = 10
        
        # Prepare the command for First Order Motion Model
        cmd = [
            'python', 'demo.py',
            '--config', CONFIG_PATH,
            '--driving_video', driving_video,
            '--source_image', source_image,
            '--checkpoint', CHECKPOINT_PATH,
            '--result_video', output_path,
            '--relative',
            '--adapt_scale'
        ]
        
        # Change to First Order Model directory
        original_cwd = os.getcwd()
        os.chdir(FOM_PATH)
        
        animation_jobs[job_id]['progress'] = 30
        
        # Run the animation
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
        
        os.chdir(original_cwd)
        
        if result.returncode == 0:
            animation_jobs[job_id]['status'] = 'completed'
            animation_jobs[job_id]['progress'] = 100
            animation_jobs[job_id]['video_url'] = url_for('static', filename=f'results/{os.path.basename(output_path)}')
        else:
            animation_jobs[job_id]['status'] = 'failed'
            animation_jobs[job_id]['error'] = result.stderr
            
    except subprocess.TimeoutExpired:
        animation_jobs[job_id]['status'] = 'failed'
        animation_jobs[job_id]['error'] = 'Animation timeout after 5 minutes'
    except Exception as e:
        animation_jobs[job_id]['status'] = 'failed'
        animation_jobs[job_id]['error'] = str(e)

def preprocess_image(image_path):
    """
    Preprocess image for First Order Motion Model
    - Resize to 256x256
    - Crop to face if possible
    """
    try:
        img = cv2.imread(image_path)
        
        # Resize to 256x256 (FOM standard)
        img_resized = cv2.resize(img, (256, 256))
        
        # Save processed image
        processed_path = image_path.replace('.', '_processed.')
        cv2.imwrite(processed_path, img_resized)
        
        return processed_path
    except Exception as e:
        print(f"Error preprocessing image: {e}")
        return None

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/upload', methods=['POST'])
def upload_file():
    if 'file' not in request.files:
        return jsonify({'error': 'No file selected'}), 400
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400
    
    if file and allowed_file(file.filename):
        # Generate unique filename
        filename = str(uuid.uuid4()) + '.' + file.filename.rsplit('.', 1)[1].lower()
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        
        # Save uploaded file
        file.save(filepath)
        
        # Preprocess the image for First Order Motion Model
        processed_path = preprocess_image(filepath)
        
        if processed_path:
            return jsonify({
                'success': True,
                'original_image': url_for('static', filename=f'uploads/{filename}'),
                'processed_image': url_for('static', filename=f'uploads/{os.path.basename(processed_path)}'),
                'image_id': filename.split('.')[0]
            })
        else:
            return jsonify({'error': 'Failed to process image'}), 500
    
    return jsonify({'error': 'Invalid file type. Please upload PNG, JPG, or GIF files.'}), 400

@app.route('/animate', methods=['POST'])
def animate():
    data = request.get_json()
    image_id = data.get('image_id')
    text = data.get('text', '')
    animation_style = data.get('animation_style', 'default')
    
    if not image_id:
        return jsonify({'error': 'No image ID provided'}), 400
    
    # Find the processed image
    processed_image = None
    for ext in ['jpg', 'jpeg', 'png']:
        potential_path = os.path.join(app.config['UPLOAD_FOLDER'], f'{image_id}_processed.{ext}')
        if os.path.exists(potential_path):
            processed_image = potential_path
            break
    
    if not processed_image:
        return jsonify({'error': 'Processed image not found'}), 404
    
    # Create or select driving video based on text/style
    driving_video = create_driving_video_from_text(text, animation_style)
    
    if not os.path.exists(driving_video):
        return jsonify({'error': 'Driving video not available. Please add driving videos to the driving_videos folder.'}), 500
    
    # Generate output path
    job_id = str(uuid.uuid4())
    output_filename = f'animated_{job_id}.mp4'
    output_path = os.path.join(app.config['RESULTS_FOLDER'], output_filename)
    
    # Initialize job tracking
    animation_jobs[job_id] = {
        'status': 'queued',
        'progress': 0,
        'created_at': time.time(),
        'text': text,
        'style': animation_style
    }
    
    # Start animation in background thread
    thread = threading.Thread(
        target=run_first_order_model,
        args=(processed_image, driving_video, output_path, job_id)
    )
    thread.daemon = True
    thread.start()
    
    return jsonify({
        'success': True,
        'job_id': job_id,
        'status': 'queued',
        'message': 'Animation job started'
    })

@app.route('/animation_status/<job_id>')
def get_animation_status(job_id):
    if job_id not in animation_jobs:
        return jsonify({'error': 'Job not found'}), 404
    
    job = animation_jobs[job_id]
    
    response = {
        'job_id': job_id,
        'status': job['status'],
        'progress': job['progress'],
        'created_at': job['created_at']
    }
    
    if job['status'] == 'completed' and 'video_url' in job:
        response['video_url'] = job['video_url']
    elif job['status'] == 'failed' and 'error' in job:
        response['error'] = job['error']
    
    return jsonify(response)

@app.route('/setup_guide')
def setup_guide():
    """
    Provide setup instructions for First Order Motion Model
    """
    guide = {
        'steps': [
            {
                'title': 'Clone First Order Motion Model',
                'command': 'git clone https://github.com/AliaksandrSiarohin/first-order-model.git',
                'description': 'Download the repository to your system'
            },
            {
                'title': 'Install Dependencies',
                'command': 'cd first-order-model && pip install -r requirements.txt',
                'description': 'Install required Python packages'
            },
            {
                'title': 'Download Pre-trained Models',
                'command': 'Download from: https://drive.google.com/open?id=1PyQJmkdCsAkOYwUyaj_l-l0as-iLDgeH',
                'description': 'Download vox-cpk.pth.tar and place in checkpoints/ folder'
            },
            {
                'title': 'Update Paths in Flask App',
                'command': 'Edit FOM_PATH variable to point to your first-order-model directory',
                'description': 'Make sure CHECKPOINT_PATH and CONFIG_PATH are correct'
            },
            {
                'title': 'Add Driving Videos',
                'command': 'Place talking video samples in static/driving_videos/',
                'description': 'You need sample videos of people talking to drive the animation'
            }
        ],
        'requirements': [
            'Python 3.6+',
            'GPU with CUDA support (recommended)',
            'At least 4GB RAM',
            'First Order Motion Model dependencies'
        ]
    }
    
    return jsonify(guide)

@app.route('/test_fom')
def test_fom():
    """
    Test if First Order Motion Model is properly set up
    """
    tests = []
    
    # Check if FOM directory exists
    tests.append({
        'test': 'First Order Model Directory',
        'passed': os.path.exists(FOM_PATH),
        'path': FOM_PATH
    })
    
    # Check if checkpoint exists
    tests.append({
        'test': 'Checkpoint File',
        'passed': os.path.exists(CHECKPOINT_PATH),
        'path': CHECKPOINT_PATH
    })
    
    # Check if config exists
    tests.append({
        'test': 'Config File',
        'passed': os.path.exists(CONFIG_PATH),
        'path': CONFIG_PATH
    })
    
    # Check if demo.py exists
    demo_path = os.path.join(FOM_PATH, 'demo.py')
    tests.append({
        'test': 'Demo Script',
        'passed': os.path.exists(demo_path),
        'path': demo_path
    })
    
    all_passed = all(test['passed'] for test in tests)
    
    return jsonify({
        'ready': all_passed,
        'tests': tests,
        'message': 'All tests passed! Ready for animation.' if all_passed else 'Setup incomplete. Check failed tests.'
    })

if __name__ == '__main__':
    print("Flask Talking Avatar App with First Order Motion Model")
    print("=" * 50)
    print("Setup required:")
    print("1. Clone First Order Motion Model")
    print("2. Download pre-trained checkpoints")
    print("3. Update FOM_PATH in this script")
    print("4. Add driving videos to static/driving_videos/")
    print("5. Visit /test_fom to verify setup")
    print("6. Visit /setup_guide for detailed instructions")
    print("=" * 50)
    
    app.run(debug=True)


# Enhanced HTML template with First Order Motion Model integration
ENHANCED_HTML_TEMPLATE = '''
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>AI Talking Avatar Creator</title>
    <style>
        * {
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }
        
        body {
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            min-height: 100vh;
            padding: 20px;
        }
        
        .container {
            max-width: 900px;
            margin: 0 auto;
            background: white;
            border-radius: 20px;
            box-shadow: 0 20px 40px rgba(0,0,0,0.1);
            overflow: hidden;
        }
        
        .header {
            background: linear-gradient(90deg, #4facfe 0%, #00f2fe 100%);
            color: white;
            padding: 30px;
            text-align: center;
        }
        
        .header h1 {
            font-size: 2.5em;
            margin-bottom: 10px;
        }
        
        .setup-status {
            background: #f8f9fa;
            padding: 20px;
            border-bottom: 1px solid #dee2e6;
        }
        
        .status-indicator {
            display: inline-block;
            width: 12px;
            height: 12px;
            border-radius: 50%;
            margin-right: 8px;
        }
        
        .status-ready { background: #28a745; }
        .status-not-ready { background: #dc3545; }
        
        .content {
            padding: 40px;
        }
        
        .upload-section, .animation-section {
            margin-bottom: 40px;
        }
        
        .file-upload {
            border: 3px dashed #ddd;
            border-radius: 15px;
            padding: 40px;
            text-align: center;
            transition: all 0.3s ease;
            cursor: pointer;
        }
        
        .file-upload:hover {
            border-color: #4facfe;
            background: #f8f9ff;
        }
        
        .file-input {
            display: none;
        }
        
        .btn {
            background: linear-gradient(90deg, #4facfe 0%, #00f2fe 100%);
            color: white;
            border: none;
            padding: 15px 30px;
            border-radius: 25px;
            font-size: 1.1em;
            cursor: pointer;
            transition: transform 0.2s;
            margin: 5px;
        }
        
        .btn:hover {
            transform: translateY(-2px);
        }
        
        .btn:disabled {
            background: #ccc;
            transform: none;
            cursor: not-allowed;
        }
        
        .preview-section {
            display: none;
            margin-top: 30px;
        }
        
        .image-preview {
            text-align: center;
            margin-bottom: 30px;
        }
        
        .preview-img {
            max-width: 300px;
            max-height: 300px;
            border-radius: 15px;
            box-shadow: 0 10px 20px rgba(0,0,0,0.1);
        }
        
        .animation-controls {
            background: #f8f9fa;
            padding: 30px;
            border-radius: 15px;
        }
        
        .form-group {
            margin-bottom: 20px;
        }
        
        .form-group label {
            display: block;
            font-weight: bold;
            margin-bottom: 8px;
            color: #333;
        }
        
        .form-group input, .form-group select, .form-group textarea {
            width: 100%;
            padding: 12px;
            border: 2px solid #ddd;
            border-radius: 8px;
            font-size: 1em;
        }
        
        .progress-bar {
            width: 100%;
            height: 20px;
            background: #e9ecef;
            border-radius: 10px;
            overflow: hidden;
            margin: 10px 0;
        }
        
        .progress-fill {
            height: 100%;
            background: linear-gradient(90deg, #4facfe 0%, #00f2fe 100%);
            transition: width 0.3s ease;
            width: 0%;
        }
        
        .status-message {
            margin-top: 20px;
            padding: 15px;
            border-radius: 8px;
            text-align: center;
            display: none;
        }
        
        .status-success { background: #d4edda; color: #155724; }
        .status-error { background: #f8d7da; color: #721c24; }
        .status-processing { background: #d1ecf1; color: #0c5460; }
        
        .video-result {
            display: none;
            margin-top: 30px;
            text-align: center;
        }
        
        .result-video {
            max-width: 100%;
            border-radius: 15px;
            box-shadow: 0 10px 20px rgba(0,0,0,0.1);
        }
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>🤖 AI Talking Avatar Creator</h1>
            <p>Upload a photo and animate it with First Order Motion Model</p>
        </div>
        
        <div class="setup-status" id="setupStatus">
            <span class="status-indicator status-not-ready" id="statusIndicator"></span>
            <span id="statusText">Checking First Order Motion Model setup...</span>
            <button class="btn" onclick="checkSetup()" style="float: right;">🔄 Check Setup</button>
        </div>
        
        <div class="content">
            <div class="upload-section">
                <h2>Step 1: Upload Your Photo</h2>
                <div class="file-upload" onclick="document.getElementById('fileInput').click()">
                    <div style="font-size: 3em; color: #4facfe; margin-bottom: 20px;">📸</div>
                    <div style="font-size: 1.2em; color: #666; margin-bottom: 20px;">Click to upload or drag and drop an image</div>
                    <button class="btn">Choose Image</button>
                    <input type="file" id="fileInput" class="file-input" accept="image/*">
                </div>
            </div>
            
            <div class="preview-section" id="previewSection">
                <div class="image-preview">
                    <h3>Your Photo (Processed for Animation)</h3>
                    <img id="previewImg" class="preview-img" alt="Preview">
                </div>
                
                <div class="animation-controls">
                    <h2>Step 2: Animate Your Avatar</h2>
                    
                    <div class="form-group">
                        <label for="textInput">What should your avatar say?</label>
                        <textarea id="textInput" placeholder="Enter the text for your avatar to speak..."></textarea>
                    </div>
                    
                    <div class="form-group">
                        <label for="animationStyle">Animation Style</label>
                        <select id="animationStyle">
                            <option value="default">Natural Speaking</option>
                            <option value="happy">Happy/Enthusiastic</option>
                            <option value="serious">Serious/Professional</option>
                            <option value="calm">Calm/Gentle</option>
                        </select>
                    </div>
                    
                    <button class="btn" onclick="startAnimation()" id="animateBtn">
                        🎬 Create Talking Animation
                    </button>
                    
                    <div class="progress-bar" id="progressBar" style="display: none;">
                        <div class="progress-fill" id="progressFill"></div>
                    </div>
                </div>
                
                <div class="status-message" id="statusMessage"></div>
                
                <div class="video-result" id="videoResult">
                    <h3>Your Talking Avatar:</h3>
                    <video id="resultVideo" class="result-video" controls>
                        Your browser does not support the video tag.
                    </video>
                    <div style="margin-top: 20px;">
                        <button class="btn" onclick="downloadVideo()">⬇️ Download Video</button>
                        <button class="btn" onclick="createAnother()">🔄 Create Another</button>
                    </div>
                </div>
            </div>
        </div>
    </div>
    
    <script>
        let currentImageId = null;
        let currentJobId = null;
        let statusCheckInterval = null;
        
        // Check setup on page load
        window.addEventListener('load', checkSetup);
        
        function checkSetup() {
            fetch('/test_fom')
                .then(response => response.json())
                .then(data => {
                    const indicator = document.getElementById('statusIndicator');
                    const statusText = document.getElementById('statusText');
                    
                    if (data.ready) {
                        indicator.className = 'status-indicator status-ready';
                        statusText.textContent = 'First Order Motion Model is ready!';
                    } else {
                        indicator.className = 'status-indicator status-not-ready';
                        statusText.textContent = 'Setup required - click for instructions';
                        statusText.style.cursor = 'pointer';
                        statusText.onclick = showSetupGuide;
                    }
                })
                .catch(error => {
                    console.error('Setup check failed:', error);
                });
        }
        
        function showSetupGuide() {
            fetch('/setup_guide')
                .then(response => response.json())
                .then(data => {
                    let guide = 'Setup Instructions:\\n\\n';
                    data.steps.forEach((step, i) => {
                        guide += `${i+1}. ${step.title}\\n`;
                        guide += `   Command: ${step.command}\\n`;
                        guide += `   ${step.description}\\n\\n`;
                    });
                    alert(guide);
                });
        }
        
        // File upload handling
        const fileInput = document.getElementById('fileInput');
        fileInput.addEventListener('change', handleFileSelect);
        
        function handleFileSelect() {
            const file = fileInput.files[0];
            if (!file) return;
            
            showStatus('Uploading and processing image...', 'processing');
            
            const formData = new FormData();
            formData.append('file', file);
            
            fetch('/upload', {
                method: 'POST',
                body: formData
            })
            .then(response => response.json())
            .then(data => {
                if (data.success) {
                    document.getElementById('previewImg').src = data.processed_image;
                    currentImageId = data.image_id;
                    document.getElementById('previewSection').style.display = 'block';
                    showStatus('Image uploaded and processed! Ready for animation.', 'success');
                } else {
                    showStatus('Error: ' + data.error, 'error');
                }
            })
            .catch(error => {
                showStatus('Upload failed: ' + error.message, 'error');
            });
        }
        
        function startAnimation() {
            if (!currentImageId) {
                showStatus('Please upload an image first', 'error');
                return;
            }
            
            const text = document.getElementById('textInput').value.trim();
            if (!text) {
                showStatus('Please enter text for the avatar to speak', 'error');
                return;
            }
            
            const animationStyle = document.getElementById('animationStyle').value;
            const animateBtn = document.getElementById('animateBtn');
            
            animateBtn.disabled = true;
            animateBtn.textContent = '🔄 Starting Animation...';
            showProgress(0);
            
            fetch('/animate', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json'
                },
                body: JSON.stringify({
                    image_id: currentImageId,
                    text: text,
                    animation_style: animationStyle
                })
            })
            .then(response => response.json())
            .then(data => {
                if (data.success) {
                    currentJobId = data.job_id;
                    showStatus('Animation started! Processing with AI...', 'processing');
                    startStatusChecking();
                } else {
                    showStatus('Failed to start animation: ' + data.message, 'error');
                    resetAnimateButton();
                }
            })
            .catch(error => {
                showStatus('Animation failed: ' + error.message, 'error');
                resetAnimateButton();
            });
        }
        
        function startStatusChecking() {
            statusCheckInterval = setInterval(checkAnimationStatus, 2000);
        }
        
        function checkAnimationStatus() {
            if (!currentJobId) return;
            
            fetch(`/animation_status/${currentJobId}`)
                .then(response => response.json())
                .then(data => {
                    showProgress(data.progress || 0);
                    
                    if (data.status === 'completed') {
                        clearInterval(statusCheckInterval);
                        showStatus('Animation completed!', 'success');
                        document.getElementById('resultVideo').src = data.video_url;
                        document.getElementById('videoResult').style.display = 'block';
                        resetAnimateButton();
                    } else if (data.status === 'failed') {
                        clearInterval(statusCheckInterval);
                        showStatus('Animation failed: ' + (data.error || 'Unknown error'), 'error');
                        resetAnimateButton();
                    } else {
                        // Still processing
                        const statusTexts = {
                            'queued': 'Queued for processing...',
                            'processing': 'AI is animating your avatar...'
                        };
                        showStatus(statusTexts[data.status] || 'Processing...', 'processing');
                    }
                })
                .catch(error => {
                    console.error('Status check failed:', error);
                });
        }
        
        function showProgress(percent) {
            const progressBar = document.getElementById('progressBar');
            const progressFill = document.getElementById('progressFill');
            
            if (percent > 0) {
                progressBar.style.display = 'block';
                progressFill.style.width = percent + '%';
            } else {
                progressBar.style.display = 'none';
            }
        }
        
        function resetAnimateButton() {
            const animateBtn = document.getElementById('animateBtn');
            animateBtn.disabled = false;
            animateBtn.textContent = '🎬 Create Talking Animation';
            showProgress(0);
        }
        
        function showStatus(message, type) {
            const statusMessage = document.getElementById('statusMessage');
            statusMessage.textContent = message;
            statusMessage.className = `status-message status-${type}`;
            statusMessage.style.display = 'block';
        }
        
        function downloadVideo() {
            const video = document.getElementById('resultVideo');
            if (video.src) {
                const a = document.createElement('a');
                a.href = video.src;
                a.download = 'animated_avatar.mp4';
                a.click();
            }
        }
        
        function createAnother() {
            document.getElementById('textInput').value = '';
            document.getElementById('videoResult').style.display = 'none';
            showStatus('Ready to create another animation!', 'success');
        }
    </script>
</body>
</html>
'''

# Save the enhanced template
def create_enhanced_template():
    template_dir = 'templates'
    os.makedirs(template_dir, exist_ok=True)
    
    with open('templates/index.html', 'w') as f:
        f.write(ENHANCED_HTML_TEMPLATE)
