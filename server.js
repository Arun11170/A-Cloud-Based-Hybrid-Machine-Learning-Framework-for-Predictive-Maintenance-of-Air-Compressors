/*
  =============================================================================
  VibeGuard Backend Server - MongoDB Atlas Bridge
  =============================================================================
  This lightweight server connects directly to your MongoDB Atlas cluster:
  mongodb+srv://<db_username>:<db_password>@cluster0.f9i6y1l.mongodb.net/

  It provides:
  1. POST /api/sensor - Receives vibration data from ESP32 and saves to MongoDB.
  2. GET  /api/sensor - Serves live telemetry data to your Web Dashboard.
  =============================================================================
*/

const express = require('express');
const mongoose = require('mongoose');
const cors = require('cors');

const app = express();
app.use(cors());
app.use(express.json());

// MONGO_URI with user credentials for Cluster0 (f9i6y1l)
const MONGO_URI = process.env.MONGO_URI || "mongodb+srv://PRAVINARUN:RJPravin%241711@cluster0.f9i6y1l.mongodb.net/iot_vibration_db?retryWrites=true&w=majority";

// Define Sensor Schema & Model
const SensorSchema = new mongoose.Schema({
  device_id: { type: String, default: "esp32_vibration_sensor_01" },
  vibration_detected: Boolean,
  raw_value: Number,
  timestamp: { type: String, default: () => new Date().toISOString() },
  created_at: { type: Date, default: Date.now }
});

const VibrationLog = mongoose.model('VibrationLog', SensorSchema, 'vibration_logs');

// Connect to MongoDB Atlas
mongoose.connect(MONGO_URI)
  .then(() => console.log('✅ Connected successfully to MongoDB Atlas Cluster0 (f9i6y1l)!'))
  .catch(err => console.error('❌ MongoDB Atlas Connection Error:', err));

// POST Endpoint - ESP32 sends sensor state
app.post('/api/sensor', async (req, res) => {
  try {
    const { device_id, raw_value, timestamp } = req.body;
    const isVibrating = (raw_value === 1);

    const newLog = new VibrationLog({
      device_id: device_id || "esp32_vibration_sensor_01",
      vibration_detected: isVibrating,
      raw_value: raw_value,
      timestamp: timestamp || new Date().toISOString()
    });

    await newLog.save();
    console.log(`[SAVED TO MONGO] ${timestamp} - Raw Value: ${raw_value}`);
    res.status(201).json({ success: true, message: "Document inserted into MongoDB Atlas" });
  } catch (error) {
    console.error("Error saving document:", error);
    res.status(500).json({ success: false, error: error.message });
  }
});

// GET Endpoint - Dashboard fetches latest sensor logs
app.get('/api/sensor', async (req, res) => {
  try {
    const logs = await VibrationLog.find().sort({ created_at: -1 }).limit(30);
    const latest = logs[0] || { raw_value: 0, timestamp: new Date().toISOString() };
    
    res.json({
      state: latest.raw_value,
      vibration_detected: latest.vibration_detected,
      timestamp: latest.timestamp,
      device: latest.device_id,
      history: logs
    });
  } catch (error) {
    res.status(500).json({ error: error.message });
  }
});

// Start Server on Port 5000
const PORT = process.env.PORT || 5000;
app.listen(PORT, () => {
  console.log(`🚀 VibeGuard Bridge Server running on http://localhost:${PORT}`);
});
