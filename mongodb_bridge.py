"""
=============================================================================
VibeGuard IoT - MongoDB Atlas Bridge Server (REST API Version)
=============================================================================
Uses MongoDB Atlas Data API over HTTPS port 443 - works on ALL networks.
Port 27017 is blocked by many networks (mobile hotspots, etc.).
This version uses HTTP REST POST requests instead of the MongoDB driver.
=============================================================================
"""

import datetime
import requests
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS

app = Flask(__name__, static_folder='dashboard')
CORS(app)

# MongoDB Atlas Data API Settings
# Get your API key from: MongoDB Atlas > Data API (or App Services > Data API)
# If Data API is not visible, use the Trigger-based API shown below.
ATLAS_BASE_URL = "https://data.mongodb-api.com/app/data-f9i6y1l/endpoint/data/v1"
ATLAS_API_KEY  = "PASTE_YOUR_DATA_API_KEY_HERE"

# Database settings
DATA_SOURCE = "Cluster0"
DATABASE    = "iot_vibration_db"
COLLECTION  = "vibration_logs"

def atlas_insert(document):
    """Insert a document into MongoDB Atlas using REST Data API over HTTPS port 443."""
    url = f"{ATLAS_BASE_URL}/action/insertOne"
    headers = {
        "Content-Type": "application/json",
        "api-key": ATLAS_API_KEY
    }
    payload = {
        "dataSource": DATA_SOURCE,
        "database":   DATABASE,
        "collection": COLLECTION,
        "document":   document
    }
    resp = requests.post(url, json=payload, headers=headers, timeout=10)
    return resp

def atlas_find_recent(limit=30):
    """Fetch recent documents from MongoDB Atlas over HTTPS port 443."""
    url = f"{ATLAS_BASE_URL}/action/find"
    headers = {
        "Content-Type": "application/json",
        "api-key": ATLAS_API_KEY
    }
    payload = {
        "dataSource": DATA_SOURCE,
        "database":   DATABASE,
        "collection": COLLECTION,
        "sort":  {"epoch_time": -1},
        "limit": limit
    }
    resp = requests.post(url, json=payload, headers=headers, timeout=10)
    if resp.status_code == 200:
        return resp.json().get("documents", [])
    return []

# Serve Web Dashboard Frontend
@app.route('/')
def serve_dashboard():
    return send_from_directory('dashboard', 'index.html')

@app.route('/<path:path>')
def serve_static(path):
    return send_from_directory('dashboard', path)

# POST Endpoint - Receives data from ESP32 & stores in MongoDB Atlas via REST API
@app.route('/api/sensor', methods=['POST'])
def receive_sensor_data():
    try:
        data = request.json or {}
        raw_val  = int(data.get('raw_value', 0))
        timestamp = data.get('timestamp', datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
        device_id = data.get('device_id', 'esp32_vibration_sensor_01')

        document = {
            "device_id":          device_id,
            "vibration_detected": (raw_val == 1),
            "raw_value":          raw_val,
            "timestamp":          timestamp,
            "epoch_time":         int(datetime.datetime.now().timestamp())
        }

        result = atlas_insert(document)
        if result.status_code in (200, 201):
            print(f"[MONGODB INSERTED] Time: {timestamp} | State: {raw_val}")
            return jsonify({"status": "success", "message": "Stored in MongoDB Atlas"}), 201
        else:
            print(f"[MONGODB ERROR] Status {result.status_code}: {result.text}")
            return jsonify({"status": "error", "message": result.text}), 500

    except Exception as err:
        print(f"[ERROR] {err}")
        return jsonify({"status": "error", "message": str(err)}), 500

# GET Endpoint - Dashboard fetches live logs from MongoDB Atlas
@app.route('/api/sensor', methods=['GET'])
def get_sensor_data():
    try:
        logs = atlas_find_recent(30)
        latest = logs[0] if logs else {"raw_value": 0, "vibration_detected": False,
                                       "timestamp": "No data yet", "device_id": "esp32_vibration_01"}
        return jsonify({
            "state":             latest.get('raw_value', 0),
            "vibration_detected": latest.get('vibration_detected', False),
            "timestamp":         latest.get('timestamp', ''),
            "device":            latest.get('device_id', 'esp32_vibration_01'),
            "history":           logs
        })
    except Exception as err:
        return jsonify({"status": "error", "message": str(err)}), 500

if __name__ == '__main__':
    print("-----------------------------------------------------------------")
    print("VibeGuard MongoDB Bridge Server (REST API via HTTPS port 443)")
    print("Server running at: http://localhost:5000")
    print("Dashboard at:      http://localhost:5000")
    print("-----------------------------------------------------------------")
    print("NOTE: Add your Atlas Data API key in ATLAS_API_KEY variable above!")
    print("-----------------------------------------------------------------")
    app.run(host='0.0.0.0', port=5000, debug=True)
