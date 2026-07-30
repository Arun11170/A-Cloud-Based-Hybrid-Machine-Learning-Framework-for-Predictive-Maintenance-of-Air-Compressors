# AirCompressorAI
**Cloud-Based Predictive Maintenance and Anomaly Detection System for Air Compressor Machines**

This repository contains the complete end-to-end infrastructure for monitoring industrial air compressors, utilizing custom ESP32 firmware, a Python FastAPI backend hosted on Supabase, and a production-grade React 18 dashboard.

## Architecture Overview

The system architecture follows a unidirectional, decoupled data flow designed for robust industrial IoT telemetry:

1. **ESP32 Firmware (C++ / PlatformIO)**
   - Interfaces with ADXL345 (Vibration) and DS18B20 (Temperature) sensors.
   - Collects telemetry at hardware-level, caches it in an internal FreeRTOS queue, and performs batch uploads via secure TLS to the cloud backend.
2. **Supabase (PostgreSQL Database)**
   - Acts as the primary persistent data store for telemetry logs, ML artifacts, and prediction results.
3. **FastAPI Backend (Python)**
   - Serves as the central API gateway and orchestration engine.
   - Interfaces directly with Supabase using the PostgREST API.
   - Executes the dual-model anomaly detection inference pipeline (MTSCDS and EILOF algorithms) upon receiving new telemetry.
4. **React Dashboard (TypeScript / Vite / TailwindCSS)**
   - A highly responsive, real-time SPA utilizing `React Query` to poll the FastAPI gateway every 2 seconds.
   - Displays real-time metrics, historical charts (Recharts), and orchestrates model retraining. *It never communicates directly with the database.*

## Folder Structure

```
d:\AirCompressorAI\
├── backend/                  # Python FastAPI API & Machine Learning engine
│   ├── deployment/           # Contains the fastapi router logic
│   └── (ML models)           # EILOF, MTSCDS algorithms and saved artifacts
├── firmware/                 # C++ PlatformIO ESP32 hardware code
│   └── src/                  # Main.cpp, Sensor logic, Queue, WiFi/TLS manager
├── frontend/                 # React 18 + Vite SPA Dashboard
│   ├── src/api/              # Centralized Axios client and React Query hooks
│   ├── src/components/       # Reusable shadcn/ui components (MetricCards, Badges)
│   └── src/pages/            # Lazy-loaded route views (LiveMonitoring, Models, etc)
└── README.md                 # Project documentation
```

## Installation Guide

### Prerequisites
- Node.js >= 18 (for the Frontend)
- Python >= 3.10 (for the Backend)
- PlatformIO Core (for the Firmware)

### 1. Backend Setup
```bash
cd backend
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt

# Start the development server
uvicorn deployment.fastapi.main:app --reload --port 8000
```

### 2. Frontend Setup
```bash
cd frontend
npm install

# Start the Vite development server
npm run dev
```

### 3. Firmware Setup
```bash
cd firmware
# Edit src/main.cpp to include your specific WiFi credentials if not using env vars
pio run -t upload
```

## API Documentation

The central API gateway is hosted by the FastAPI server (default: `http://localhost:8000`).
The full interactive OpenAPI documentation is automatically available at:
`http://localhost:8000/docs`

**Core Endpoints:**
- `GET /api/v1/health` - System operational status.
- `GET /api/v1/telemetry/latest` - Most recent sensor vector.
- `GET /api/v1/telemetry/history` - Historical sensor arrays for charting.
- `GET /api/v1/prediction/latest` - Latest dual-model inference output.
- `GET /api/v1/training/status` - Current ML orchestrator baseline state.
- `POST /api/v1/training/start` - Trigger new baseline collection and training.

## Environment Variables

**Backend (`backend/.env`):**
- `SUPABASE_URL`: Your Supabase project URL.
- `SUPABASE_KEY`: Your Supabase Service Role key (for backend writes).

**Frontend (`frontend/.env`):**
- *None strictly required.* The frontend defaults to `http://localhost:8000/api/v1` but can be dynamically overridden in the browser via the Dashboard Settings page (persisted in LocalStorage).

## Deployment Instructions

1. **Database**: Spin up a Supabase project and execute the SQL schema migrations to create the `telemetry` and `predictions` tables.
2. **Backend**: Containerize the FastAPI application using Docker (or deploy to a PaaS like Render/Heroku). Ensure the `SUPABASE_URL` and `SUPABASE_KEY` env vars are securely injected.
3. **Frontend**: Build the static React application using `npm run build`. Serve the generated `/dist` folder via a static CDN like Vercel, Netlify, or Nginx.
4. **Firmware**: Flash the production ESP32 hardware using PlatformIO, ensuring the `serverName` securely points to your deployed FastAPI backend URL.
