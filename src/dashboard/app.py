from flask import Flask, render_template, jsonify, Response, request, redirect, url_for, session
import sys
import os
import cv2
import time
import threading
from functools import wraps

# Add parent directory to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from database import get_recent_alerts
from shared_state import frame_state

app = Flask(__name__)
app.secret_key = 'super_secret_key_for_poc'

# --- RBAC ---
def admin_required(f):
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if 'user' not in session or session['user'] != 'admin':
            return redirect(url_for('login'))
        return f(*args, **kwargs)
    return decorated_function

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form.get('username')
        password = request.form.get('password')
        # Dummy credentials
        if username == 'admin' and password == 'admin123':
            session['user'] = 'admin'
            return redirect(url_for('index'))
        else:
            return render_template('login.html', error="Invalid credentials")
    return render_template('login.html')

@app.route('/logout')
def logout():
    session.pop('user', None)
    return redirect(url_for('login'))

# --- MAIN ROUTES ---

@app.route('/')
@admin_required
def index():
    return render_template('index.html')

def generate_frames():
    while True:
        frame = frame_state.get_frame()
        if frame is None:
            time.sleep(0.1)
            continue
            
        # Encode frame
        ret, buffer = cv2.imencode('.jpg', frame)
        if not ret:
            continue
            
        frame_bytes = buffer.tobytes()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
        
        time.sleep(0.03) # Limit FPS for stream

@app.route('/video_feed')
@admin_required
def video_feed():
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

# --- API ---

@app.route('/api/alerts')
@admin_required
def api_alerts():
    alerts = get_recent_alerts(limit=50)
    return jsonify(alerts)

@app.route('/api/stats')
@admin_required
def api_stats():
    alerts = get_recent_alerts(limit=100)
    stats = {
        'total': len(alerts),
        'critical': sum(1 for a in alerts if a['severity'] == 'HIGH' or a['level'] == 'CRITICAL'),
        'warning': sum(1 for a in alerts if a['severity'] == 'MEDIUM' or a['level'] == 'WARNING'),
        'info': sum(1 for a in alerts if a['severity'] == 'LOW' or a['level'] == 'INFO')
    }
    return jsonify(stats)

@app.route('/api/system_health')
@admin_required
def api_health():
    # Mock system health
    import psutil
    cpu = psutil.cpu_percent()
    ram = psutil.virtual_memory().percent
    return jsonify({'cpu': cpu, 'ram': ram, 'status': 'ONLINE'})

if __name__ == '__main__':
    # Standalone run (for testing only, usually run via main_har.py)
    app.run(debug=True, port=5000)
