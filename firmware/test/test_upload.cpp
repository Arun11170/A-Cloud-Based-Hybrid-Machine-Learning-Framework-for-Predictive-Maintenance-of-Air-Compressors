/**
 * @file    test/test_upload.cpp
 * @brief   Manual Test Harness — Single-Packet Supabase Upload
 *
 * Build & flash with:
 *   pio run -e test_upload -t upload
 *   pio device monitor
 *
 * -----------------------------------------------------------------------
 * WHAT THIS TESTS
 * -----------------------------------------------------------------------
 *   - TLS handshake with Supabase using ISRG Root X1 from certs.h
 *   - Correct PostgREST headers (apikey, Authorization, Prefer)
 *   - HTTP 201 response for a valid payload
 *   - Correct schema: exactly {temperature, acc_x, acc_y, acc_z, created_at}
 *   - Verify row appears in Supabase Table Editor after the test
 *
 * -----------------------------------------------------------------------
 * TEST SEQUENCE
 * -----------------------------------------------------------------------
 * T1 — Valid packet
 *   Flash with correct secrets.h.
 *   PASS: "[Supabase] HTTP 201 — row inserted."
 *   Verify: Open Supabase → Table Editor → sensor_data → most recent row.
 *
 * T2 — Wrong anon key
 *   Change SUPABASE_ANON_KEY in secrets.h to an invalid value.
 *   Flash.
 *   PASS: "[Supabase] HTTP 401 — permanent failure." (packet correctly dropped)
 *   Verify: No row inserted in Supabase.
 *
 * T3 — Wrong table name
 *   Temporarily change SUPABASE_TABLE in config.h to "nonexistent_table".
 *   Flash.
 *   PASS: "[Supabase] HTTP 404 or 400 — permanent failure." (packet dropped)
 *
 * T4 — TLS verification
 *   Monitor Serial for any TLS error.  A successful 201 confirms that the
 *   root CA certificate in certs.h matches your Supabase project's chain.
 *   If you see "MBEDTLS_ERR_X509_CERT_VERIFY_FAILED", update certs.h with
 *   the correct root CA (see instructions in certs.h).
 */

#include <Arduino.h>
#include <ArduinoJson.h>
#include "../src/network/wifi_manager.h"
#include "../src/network/ntp_sync.h"
#include "../src/network/supabase_client.h"

static WiFiConnectionManager wifiMgr;
static NTPSync               ntp;
static SupabaseRESTClient    supabase;

// Synthetic sensor values that fall within backend validation bounds
static constexpr float TEST_TEMP  =  25.1250f;   // °C  — room temperature
static constexpr float TEST_ACC_X =   0.0392f;   // m/s² — slight tilt
static constexpr float TEST_ACC_Y =  -0.0196f;
static constexpr float TEST_ACC_Z =   9.8100f;   // m/s² — 1 g down

static bool s_testDone = false;

void setup() {
    Serial.begin(115200);
    delay(500);
    Serial.println("================================================");
    Serial.println("  TEST: Single-Packet Supabase Upload");
    Serial.println("================================================");

    // WiFi
    if (!wifiMgr.begin()) {
        Serial.println("[TEST] FAIL: WiFi did not connect. Cannot run upload test.");
        s_testDone = true;
        return;
    }

    // NTP — need a real timestamp
    if (!ntp.begin()) {
        Serial.println("[TEST] FAIL: NTP sync failed. Cannot produce valid created_at.");
        s_testDone = true;
        return;
    }

    supabase.begin();

    // Build payload
    char timestamp[25];
    ntp.getISO8601UTC(timestamp, sizeof(timestamp));

    JsonDocument doc;
    doc["temperature"] = TEST_TEMP;
    doc["acc_x"]       = TEST_ACC_X;
    doc["acc_y"]       = TEST_ACC_Y;
    doc["acc_z"]       = TEST_ACC_Z;
    doc["created_at"]  = timestamp;

    char payload[256];
    size_t slen = serializeJson(doc, payload, sizeof(payload));
    if (slen == 0 || slen >= sizeof(payload)) {
        Serial.println("[TEST] ERROR: JSON serialisation failed. Cannot run upload test.");
        s_testDone = true;
        return;
    }

    Serial.printf("[TEST] Sending payload: %s\n", payload);

    UploadResult r = supabase.uploadPacket(payload);
    switch (r) {
        case UploadResult::SUCCESS:
            Serial.println("[TEST] T1 PASS — HTTP 201. Check Supabase Table Editor.");
            break;
        case UploadResult::PERMANENT_FAILURE:
            Serial.println("[TEST] PERMANENT FAILURE — check anon key, table name, and RLS policy.");
            break;
        case UploadResult::TRANSIENT_FAILURE:
            Serial.println("[TEST] TRANSIENT FAILURE — network error or 5xx. Check TLS cert.");
            break;
    }

    s_testDone = true;
}

void loop() {
    if (s_testDone) {
        Serial.println("[TEST] Test complete. Reset ESP32 to run again.");
        delay(10000);
    }
}
