from flask import Flask, request, jsonify, send_from_directory, send_file
from flask_cors import CORS
import requests
import logging
import os
from pathlib import Path

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

app = Flask(__name__, static_folder='.', static_url_path='')
CORS(app)  # Enable CORS for frontend access

# Backend API configuration
BACKEND_URL = "http://localhost:5001"
BACKEND_TIMEOUT = 120  # Increased timeout for slow model

def check_backend_health():
    """Check if backend API is healthy"""
    try:
        response = requests.get(f"{BACKEND_URL}/health", timeout=20)  # Increased timeout for health check
        if response.status_code == 200 and response.json().get('model_loaded'):
            logger.info("✅ Backend health check successful")
            return True
        else:
            logger.warning(f"Backend health check failed with status: {response.status_code}")
            return False
    except requests.exceptions.Timeout:
        logger.error("❌ Backend health check timed out")
        return False
    except requests.exceptions.ConnectionError:
        logger.error("❌ Cannot connect to backend - is it running?")
        return False
    except requests.exceptions.RequestException as e:
        logger.error(f"❌ Backend health check failed: {e}")
        return False

@app.route('/')
def home():
    """Serve the main index.html file"""
    return send_file('index.html')

@app.route('/css/<path:filename>')
def css_files(filename):
    """Serve CSS files"""
    return send_from_directory('css', filename)

@app.route('/js/<path:filename>')
def js_files(filename):
    """Serve JavaScript files"""
    return send_from_directory('js', filename)

@app.route('/<path:filename>')
def static_files(filename):
    """Serve other static files (HTML, etc.)"""
    if filename.endswith('.html'):
        return send_file(filename)
    return send_from_directory('.', filename)

@app.route('/predict', methods=['POST'])
def predict():
    """Proxy endpoint for risk prediction - forwards to backend API"""
    try:
        # Check backend health first
        if not check_backend_health():
            logger.error("Backend API is not responding")
            return jsonify({"error": "Backend API is not available. Please ensure the backend service is running."}), 503
        
        data = request.json
        
        # Validate required fields
        required_fields = ['gender', 'age', 'medication', 'dose', 'duration']
        for field in required_fields:
            if field not in data:
                logger.warning(f"Missing required field: {field}")
                return jsonify({"error": f"Missing required field: {field}"}), 400
        
        # Forward request to backend API
        try:
            response = requests.post(
                f"{BACKEND_URL}/predict",
                json=data,
                timeout=BACKEND_TIMEOUT,
                headers={'Content-Type': 'application/json'}
            )
            
            if response.status_code == 200:
                logger.info("Prediction request forwarded successfully to backend")
                return jsonify(response.json())
            else:
                logger.error(f"Backend API returned error: {response.status_code}")
                return jsonify(response.json()), response.status_code
                
        except requests.exceptions.Timeout:
            logger.error("Backend API request timed out")
            return jsonify({"error": "Backend API request timed out. Please try again."}), 504
        except requests.exceptions.ConnectionError:
            logger.error("Failed to connect to backend API")
            return jsonify({"error": "Cannot connect to backend API. Please ensure the service is running."}), 503
        except Exception as e:
            logger.error(f"Error forwarding request to backend: {e}")
            return jsonify({"error": f"Backend communication error: {str(e)}"}), 500
        
    except ValueError as e:
        logger.error(f"ValueError in prediction: {e}")
        return jsonify({"error": str(e)}), 400
    except Exception as e:
        logger.error(f"Unexpected error in prediction: {e}")
        return jsonify({"error": f"Prediction failed: {str(e)}"}), 500

@app.route('/medications', methods=['GET'])
def medications():
    """Proxy endpoint for medications - forwards to backend API"""
    try:
        if not check_backend_health():
            return jsonify({"error": "Backend API is not available"}), 503
            
        response = requests.get(f"{BACKEND_URL}/medications", timeout=10)
        return jsonify(response.json()), response.status_code
    except Exception as e:
        logger.error(f"Error getting medications: {e}")
        return jsonify({"error": str(e)}), 500

@app.route('/health', methods=['GET'])
def health():
    """Health check endpoint that also checks backend status"""
    try:
        backend_healthy = check_backend_health()
        return jsonify({
            "status": "healthy" if backend_healthy else "degraded",
            "service": "Drug Risk Prediction Frontend",
            "backend_status": "online" if backend_healthy else "offline",
            "backend_url": BACKEND_URL
        })
    except Exception as e:
        logger.error(f"Health check failed: {e}")
        return jsonify({
            "status": "unhealthy",
            "service": "Drug Risk Prediction Frontend",
            "error": str(e)
        }), 500

@app.errorhandler(404)
def not_found(error):
    return jsonify({'error': 'Endpoint not found'}), 404

@app.errorhandler(500)
def internal_error(error):
    logger.error(f"Internal server error: {error}")
    return jsonify({'error': 'Internal server error'}), 500

if __name__ == '__main__':
    print("🚀 Starting Drug Risk Prediction Frontend")
    print("📊 Web interface: http://localhost:5000")
    print("🔗 API endpoint: http://localhost:5000/predict")
    print("💊 Available medications: http://localhost:5000/medications")
    print("🏥 Backend API should be running on: http://localhost:5001")
    print("=" * 60)
    
    # Check backend status on startup
    if check_backend_health():
        print("✅ Backend API is online")
    else:
        print("⚠️  Backend API is offline - Please start the backend service")
        print("   Run: python backend/api/app.py")
    
    print("=" * 60)
    
    app.run(debug=False, host='0.0.0.0', port=5000, threaded=True)
