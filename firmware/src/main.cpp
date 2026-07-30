/**
 * @file    main.cpp
 * @brief   AirCompressorAI ESP32 Telemetry Firmware — Entry Point
 *
 * Runtime behaviour (every UPLOAD_INTERVAL_MS = 2 000 ms):
 *   1. Read DS18B20 temperature and ADXL345 3-axis acceleration.
 *   2. Validate readings against backend TelemetrySample bounds.
 *   3. Stamp with NTP-synchronised UTC timestamp.
 *   4. POST JSON payload to Supabase sensor_data table via verified HTTPS.
 *   5. On any transient failure or WiFi loss: store payload in LittleFS queue.
 *   6. On WiFi reconnect: flush LittleFS queue in FIFO order before uploading new data.
 *   7. Hardware watchdog reboots the chip if the loop stalls >WATCHDOG_TIMEOUT_SEC.
 *
 * This firmware performs ONLY:
 *   sensor read → timestamp → JSON → HTTPS upload
 *
 * All feature engineering, preprocessing, ML inference, and anomaly
 * detection run exclusively in the cloud backend (AirCompressorAI Python).
 *
 * Supabase table  : sensor_data
 * Payload fields  : temperature, acc_x, acc_y, acc_z, created_at
 * Backend schema  : api/schemas.py  →  TelemetrySample
 * Backend consumer: deployment/inference_service.py  →  InferenceService
 */

#include <Arduino.h>
// ArduinoJson removed from main.cpp: payload is built with snprintf (PATCH 6).
// JsonDocument is still used in test/test_upload.cpp and test/test_queue.cpp.

#include "../config.h"
#include "../secrets.h"

#include "sensors/ds18b20.h"
#include "sensors/adxl345.h"
#include "network/wifi_manager.h"
#include "network/ntp_sync.h"
#include "network/supabase_client.h"
#include "queue/packet_queue.h"
#include "watchdog/watchdog.h"

// ---------------------------------------------------------------------------
// Global subsystem instances (single-threaded, declared in order of init)
// ---------------------------------------------------------------------------
static HardwareWatchdog      watchdog;
static DS18B20Sensor         ds18b20;
static ADXL345Sensor         adxl345;
static WiFiConnectionManager wifiMgr;
static NTPSync               ntp;
static SupabaseRESTClient    supabase;
static PacketQueue           packetQueue;

// ---------------------------------------------------------------------------
// Timing
// ---------------------------------------------------------------------------
static uint32_t s_lastUploadMs = 0;

// ---------------------------------------------------------------------------
// Forward declarations
// ---------------------------------------------------------------------------
static void blinkHalt(const char *msg);
static void flushQueueIfPending();

// ---------------------------------------------------------------------------
// setup()
// ---------------------------------------------------------------------------
void setup() {
    Serial.begin(115200);
    delay(500);   // Allow USB-Serial to settle before first log line

    Serial.println(F("================================================="));
    Serial.printf ("  AirCompressorAI Firmware  v%s\n", FIRMWARE_VERSION);
    Serial.println(F("================================================="));
    Serial.printf ("[Main] Upload interval : %d ms\n", UPLOAD_INTERVAL_MS);
    Serial.printf ("[Main] Offline queue   : %d packets (~%d min buffer)\n",
                   MAX_QUEUE_SIZE, (MAX_QUEUE_SIZE * UPLOAD_INTERVAL_MS) / 60000);

    // 1. Arm hardware watchdog first.
    //    Any subsystem that hangs after this point will trigger a reboot.
    watchdog.begin(WATCHDOG_TIMEOUT_SEC);
    watchdog.feed();

    // 2. Mount LittleFS for offline packet queue.
    //    Non-fatal: if it fails, packets will be dropped during outages.
    if (!packetQueue.begin()) {
        Serial.println(F("[Main] WARN: Offline queue unavailable. "
                         "Packets will be lost during WiFi outages."));
    }
    watchdog.feed();

    // 3. WiFi — non-fatal; enters offline mode and queues packets until link recovers.
    //    Moved before sensor init (PATCH 3) so a sensor cable fault does not
    //    prevent the device from ever reaching WiFi and flushing queued data.
    if (!wifiMgr.begin()) {
        Serial.println(F("[Main] WARN: Initial WiFi failed. "
                         "Operating in offline mode until link recovers."));
    }
    watchdog.feed();

    // 4. NTP time synchronisation — requires WiFi.
    //    Cycles are skipped (not queued) until time becomes valid.
    if (wifiMgr.isConnected()) {
        if (!ntp.begin()) {
            Serial.println(F("[Main] WARN: NTP sync failed on startup. "
                             "Cycles will be skipped until a valid UTC time is available."));
        }
    } else {
        Serial.println(F("[Main] INFO: NTP skipped — no WiFi. Will sync after first connect."));
    }
    watchdog.feed();

    // 5. Sensor initialisation — FATAL if either sensor is absent.
    //    The system cannot produce valid telemetry without both sensors.
    //    blinkHalt() lets the watchdog reboot so a reconnected sensor
    //    gets another chance after WATCHDOG_TIMEOUT_SEC seconds.
    //    Sensors are initialised after WiFi (PATCH 3) so boot-time connectivity
    //    is not blocked by a sensor fault.
    pinMode(LED_BUILTIN, OUTPUT);

    if (!ds18b20.begin()) {
        blinkHalt("[Main] FATAL: DS18B20 not found. "
                  "Check OneWire wiring and 4.7 kΩ pull-up on GPIO " TOSTRING(DS18B20_PIN) ".");
    }
    watchdog.feed();

    if (!adxl345.begin()) {
        blinkHalt("[Main] FATAL: ADXL345 not responding. "
                  "Check I2C wiring (SDA=GPIO21, SCL=GPIO22) and I2C address in config.h.");
    }
    watchdog.feed();

    // 6. Supabase client — build the endpoint URL and log it.
    supabase.begin();
    watchdog.feed();

    // 7. If the queue has residual packets from a previous session, flush now.
    if (wifiMgr.isConnected() && ntp.isTimeValid()) {
        flushQueueIfPending();
    }

    Serial.println(F("[Main] Setup complete. Entering telemetry loop."));
}

// ---------------------------------------------------------------------------
// loop()
// ---------------------------------------------------------------------------
void loop() {
    // Feed watchdog unconditionally at the top of every loop iteration.
    watchdog.feed();

    // Enforce upload interval — non-blocking guard.
    uint32_t now = millis();
    if (now - s_lastUploadMs < (uint32_t)UPLOAD_INTERVAL_MS) {
        delay(10);  // Yield to FreeRTOS background tasks (WiFi stack, etc.)
        return;
    }
    s_lastUploadMs = now;

    // -----------------------------------------------------------------------
    // Step 1 — WiFi health check and reconnect
    // -----------------------------------------------------------------------
    if (!wifiMgr.isConnected()) {
        if (wifiMgr.reconnect()) {
            Serial.println(F("[Main] WiFi restored. Re-syncing NTP..."));
            if (ntp.begin()) {
                flushQueueIfPending();      // Deliver buffered packets before new ones
            } else {
                Serial.println(F("[Main] WARN: NTP re-sync failed after reconnect. "
                                 "Queue flush deferred until NTP is valid."));
            }
        }
        // If still disconnected, proceed to read sensors and enqueue.
    }

    // -----------------------------------------------------------------------
    // Step 2 — Read sensors
    // -----------------------------------------------------------------------
    float temperature = 0.0f;
    float acc_x = 0.0f, acc_y = 0.0f, acc_z = 0.0f;

    if (!ds18b20.readTemperature(temperature)) {
        Serial.println(F("[Main] WARN: DS18B20 read failed. Skipping cycle."));
        return;
    }

    if (!adxl345.readAcceleration(acc_x, acc_y, acc_z)) {
        Serial.println(F("[Main] WARN: ADXL345 read failed. Skipping cycle."));
        return;
    }

    // -----------------------------------------------------------------------
    // Step 3 — Get UTC timestamp
    // -----------------------------------------------------------------------
    time_t epoch;
    time(&epoch);
    Serial.printf("[DEBUG] Epoch = %lld\n", (long long)epoch);
    char timestamp[25];   // "YYYY-MM-DDTHH:MM:SS.000Z" = 24 chars + '\0'
    if (!ntp.getISO8601UTC(timestamp, sizeof(timestamp))) {
        Serial.println(F("[Main] WARN: NTP time not yet valid. Skipping cycle."));
        return;
    }

    // -----------------------------------------------------------------------
    // Step 4 — Build JSON payload
    // -----------------------------------------------------------------------
    // Exactly five fields to match backend TelemetrySample schema.
    // 'id' is intentionally absent — Supabase auto-assigns it.
    // 'created_at' is the ISO-8601 UTC string from NTP.
    // snprintf used instead of JsonDocument to avoid heap allocation on every
    // 2 Hz cycle (PATCH 6 — eliminates malloc/free per loop iteration).
    char payload[256];
    int len = snprintf(payload, sizeof(payload),
        "{\"temperature\":%.4f,\"acc_x\":%.4f,\"acc_y\":%.4f,\"acc_z\":%.4f,\"created_at\":\"%s\"}",
        temperature, acc_x, acc_y, acc_z, timestamp);
    if (len <= 0 || len >= (int)sizeof(payload)) {
        Serial.println(F("[Main] ERROR: Payload formatting failed. Skipping cycle."));
        return;
    }

    Serial.printf("[Main] Payload: %s\n", payload);

    // -----------------------------------------------------------------------
    // Step 5 — Upload or enqueue
    // -----------------------------------------------------------------------
    if (wifiMgr.isConnected()) {
        UploadResult result = supabase.uploadPacket(payload);
        switch (result) {
            case UploadResult::SUCCESS:
                // Row delivered to Supabase. InferenceService will pick it up.
                break;

            case UploadResult::PERMANENT_FAILURE:
                // HTTP 4xx: bad credentials or malformed payload.
                // Retrying will not help — drop the packet.
                Serial.println(F("[Main] ERROR: Permanent Supabase failure. "
                                 "Verify SUPABASE_ANON_KEY and SUPABASE_TABLE."));
                break;

            case UploadResult::TRANSIENT_FAILURE:
                // HTTP 5xx or network error — queue for later retry.
                if (!packetQueue.enqueue(payload)) {
                    Serial.println(F("[Main] WARN: Queue full. Packet permanently dropped."));
                }
                break;
        }
    } else {
        // No WiFi — store for flush on reconnect.
        if (!packetQueue.enqueue(payload)) {
            Serial.println(F("[Main] WARN: No WiFi and queue full. Packet dropped."));
        }
    }
}

// ---------------------------------------------------------------------------
// Private helpers
// ---------------------------------------------------------------------------

/**
 * Flush all queued packets through the Supabase client in FIFO order.
 * Stops on the first transient failure to preserve ordering.
 * Permanently-failed packets (HTTP 4xx) are dropped to unblock the queue.
 */
static void flushQueueIfPending() {
    if (packetQueue.isEmpty()) return;

    Serial.printf("[Main] Flushing %d queued packet(s) to Supabase...\n",
                  packetQueue.size());

    packetQueue.flush([](const char *pkt) -> bool {
        UploadResult r = supabase.uploadPacket(pkt);
        if (r == UploadResult::PERMANENT_FAILURE) {
            // Drop poisoned packets (bad schema/auth) — log and continue flush.
            Serial.println(F("[Main] Dropping permanently-failed queued packet."));
            return true;   // Return true so flush advances past this packet.
        }
        return (r == UploadResult::SUCCESS);
    });
}

/**
 * Blink the built-in LED rapidly and print a fatal message.
 * Does NOT return.  The hardware watchdog will reboot the device
 * after WATCHDOG_TIMEOUT_SEC seconds, allowing a retry.
 */
static void blinkHalt(const char *msg) {
    Serial.println(msg);
    Serial.flush();   // Ensure the fatal message is fully transmitted before blinking
    Serial.printf("[Main] Hardware watchdog will reboot in %d s to retry.\n",
                  WATCHDOG_TIMEOUT_SEC);
    Serial.flush();
    uint32_t haltStart = millis();
    for (;;) {
        digitalWrite(LED_BUILTIN, HIGH);
        delay(150);
        digitalWrite(LED_BUILTIN, LOW);
        delay(150);
        // Do NOT feed watchdog here — we rely on it to perform the reboot.
        // Fallback: if the watchdog was not armed (begin() failed), force a
        // software reboot after 2× the expected watchdog timeout.
        if (millis() - haltStart > (uint32_t)(WATCHDOG_TIMEOUT_SEC * 2000UL)) {
            esp_restart();
        }
    }
}
