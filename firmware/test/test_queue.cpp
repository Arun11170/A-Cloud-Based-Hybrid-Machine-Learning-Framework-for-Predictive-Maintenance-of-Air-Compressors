/**
 * @file    test/test_queue.cpp
 * @brief   Manual Test Harness — Offline Queue Enqueue + Flush
 *
 * Build & flash with:
 *   pio run -e test_queue -t upload
 *   pio device monitor
 *
 * -----------------------------------------------------------------------
 * WHAT THIS TESTS
 * -----------------------------------------------------------------------
 *   - LittleFS mount and metadata initialisation
 *   - Enqueue N packets while WiFi is disabled
 *   - Queue size reporting
 *   - Flush in FIFO order after WiFi becomes available
 *   - Supabase receives packets in correct chronological order
 *   - Queue-full rejection (packet 501 dropped when MAX_QUEUE_SIZE=500)
 *
 * -----------------------------------------------------------------------
 * TEST SEQUENCE
 * -----------------------------------------------------------------------
 * T1 — Offline enqueue
 *   Edit secrets.h: set WIFI_SSID to a deliberately wrong SSID.
 *   Flash. Wait for "[WiFi] WARN: Could not connect".
 *   PASS: "[Queue] Enqueued." messages for every cycle.
 *   Let the device run for ~20 seconds (10 packets).
 *
 * T2 — Flush on reconnect
 *   Power off. Edit secrets.h to the correct SSID. Flash.
 *   PASS: "[Queue] Flushing N packet(s)..." on startup.
 *   PASS: "[Queue] Flush complete. Delivered: N" before new uploads begin.
 *   Verify: All N rows appear in Supabase Table Editor with ascending
 *           created_at timestamps and no gaps.
 *
 * T3 — Power-loss persistence
 *   Let device run in offline mode for ~10 seconds (enqueue ~5 packets).
 *   Power-cycle the ESP32 (press RST button).
 *   PASS: On reboot, "[Queue] Ready. N packet(s) queued." matches previous count.
 *   (Packets survive reboot because LittleFS is non-volatile flash.)
 *
 * T4 — Queue-full rejection
 *   Requires MAX_QUEUE_SIZE to be temporarily reduced (e.g. to 5) in
 *   config.h for a quick test.  Flash with wrong WiFi.
 *   PASS: "[Queue] WARN: Queue full ... Packet dropped." at packet N+1.
 *   Restore MAX_QUEUE_SIZE = 500 before production flash.
 */

#include <Arduino.h>
#include <ArduinoJson.h>
#include "../src/network/wifi_manager.h"
#include "../src/network/ntp_sync.h"
#include "../src/network/supabase_client.h"
#include "../src/queue/packet_queue.h"

static WiFiConnectionManager wifiMgr;
static NTPSync               ntp;
static SupabaseRESTClient    supabase;
static PacketQueue           queue;

static uint32_t s_cycle   = 0;
static uint32_t s_lastMs  = 0;

// Synthetic but valid sensor values for test payloads
static float s_tempBase = 24.0f;   // Will increment each cycle to prove ordering

void setup() {
    Serial.begin(115200);
    delay(500);
    Serial.println("================================================");
    Serial.println("  TEST: Offline Queue Enqueue + Flush");
    Serial.println("================================================");

    if (!queue.begin()) {
        Serial.println("[TEST] FAIL: LittleFS mount failed. Cannot run queue test.");
        return;
    }
    Serial.printf("[TEST] Queue state on boot: %d packet(s).\n", queue.size());

    supabase.begin();

    // Attempt WiFi — if it connects, proceed to flush; if not, offline mode.
    if (wifiMgr.begin()) {
        ntp.begin();
        Serial.println("[TEST] WiFi connected. Will flush existing queue, then enqueue new packets.");
    } else {
        Serial.println("[TEST] WiFi unavailable. Will enqueue packets offline. "
                       "Reflash with correct SSID to trigger flush (T2).");
    }
}

void loop() {
    uint32_t now = millis();
    if (now - s_lastMs < (uint32_t)UPLOAD_INTERVAL_MS) { delay(10); return; }
    s_lastMs = now;
    s_cycle++;

    // WiFi reconnect + flush
    if (!wifiMgr.isConnected()) {
        wifiMgr.reconnect();
    }

    if (wifiMgr.isConnected() && !queue.isEmpty()) {
        Serial.printf("[TEST] T2 — Flushing %d queued packet(s)...\n", queue.size());
        queue.flush([](const char *pkt) -> bool {
            UploadResult r = supabase.uploadPacket(pkt);
            if (r == UploadResult::PERMANENT_FAILURE) {
                Serial.println("[TEST] Dropping permanently-failed queued packet.");
                return true;
            }
            return (r == UploadResult::SUCCESS);
        });
        Serial.printf("[TEST] After flush: %d packet(s) remaining.\n", queue.size());
    }

    // Build a synthetic packet with a temperature that increments each cycle
    // so the ordering can be verified in Supabase Table Editor.
    char timestamp[25] = "1970-01-01T00:00:00.000Z";  // fallback if no NTP
    if (ntp.isTimeValid()) {
        ntp.getISO8601UTC(timestamp, sizeof(timestamp));
    }

    float temp = s_tempBase + (float)s_cycle * 0.01f;   // increments by 0.01 °C/cycle

    JsonDocument doc;
    doc["temperature"] = temp;
    doc["acc_x"]       = 0.01f * (float)s_cycle;
    doc["acc_y"]       = 0.0f;
    doc["acc_z"]       = 9.81f;
    doc["created_at"]  = timestamp;

    char payload[256];
    serializeJson(doc, payload, sizeof(payload));

    if (wifiMgr.isConnected()) {
        UploadResult r = supabase.uploadPacket(payload);
        if (r != UploadResult::SUCCESS) {
            queue.enqueue(payload);
        }
    } else {
        // T1: offline enqueue
        bool ok = queue.enqueue(payload);
        if (ok) {
            Serial.printf("[TEST] T1 — Enqueued cycle %u (queue size: %d / %d)\n",
                          s_cycle, queue.size(), MAX_QUEUE_SIZE);
        } else {
            Serial.printf("[TEST] T4 — Queue full at cycle %u. Packet dropped.\n", s_cycle);
        }
    }
}
