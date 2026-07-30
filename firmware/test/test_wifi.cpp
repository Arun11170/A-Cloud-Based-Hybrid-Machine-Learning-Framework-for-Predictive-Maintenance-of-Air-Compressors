/**
 * @file    test/test_wifi.cpp
 * @brief   Manual Test Harness — WiFi Connect / Reconnect / Offline Mode
 *
 * Build & flash with:
 *   pio run -e test_wifi -t upload
 *   pio device monitor
 *
 * -----------------------------------------------------------------------
 * TEST SEQUENCE
 * -----------------------------------------------------------------------
 * T1 — Initial connect
 *   Flash with correct SSID/password in secrets.h.
 *   PASS: "[WiFi] Connected. IP: xxx.xxx.xxx.xxx  RSSI: -xx dBm"
 *   FAIL: "[WiFi] WARN: Could not connect within ..."
 *
 * T2 — Wrong credentials
 *   Change WIFI_SSID in secrets.h to a non-existent network.
 *   Flash. PASS: timeout message after ~15 s, then "offline mode" log.
 *
 * T3 — Reconnect after AP loss
 *   With correct credentials, flash and confirm initial connect (T1).
 *   Disable the WiFi AP (turn off router or hotspot).
 *   PASS: "[WiFi] WARN: WiFi disconnected" appears within 10 s.
 *   PASS: Reconnect attempts logged every ~2 s.
 *   Re-enable AP. PASS: "[WiFi] Reconnected" within 30 s.
 *
 * T4 — RSSI / signal strength
 *   Check that logged RSSI is reasonable (typically -30 to -80 dBm).
 */

#include <Arduino.h>
#include "../src/network/wifi_manager.h"

static WiFiConnectionManager wifiMgr;
static uint32_t              cycle    = 0;
static uint32_t              lastMs   = 0;

void setup() {
    Serial.begin(115200);
    delay(500);
    Serial.println("================================================");
    Serial.println("  TEST: WiFi Connect / Reconnect");
    Serial.println("================================================");

    bool ok = wifiMgr.begin();
    if (ok) {
        Serial.printf("[TEST] T1 PASS — connected, IP: %s\n",
                      wifiMgr.getIPAddress().c_str());
    } else {
        Serial.println("[TEST] T1 INFO — initial connect failed (expected for T2).");
    }
    Serial.println("[TEST] Entering monitoring loop (checks every 2 s)...\n");
}

void loop() {
    uint32_t now = millis();
    if (now - lastMs < 2000) { delay(10); return; }
    lastMs = now;
    cycle++;

    if (wifiMgr.isConnected()) {
        Serial.printf("[TEST] Cycle %u — CONNECTED  IP: %s  RSSI: %d dBm\n",
                      cycle,
                      wifiMgr.getIPAddress().c_str(),
                      WiFi.RSSI());
    } else {
        Serial.printf("[TEST] Cycle %u — DISCONNECTED. Attempting reconnect...\n", cycle);
        if (wifiMgr.reconnect()) {
            Serial.printf("[TEST] T3 PASS — Reconnected. IP: %s\n",
                          wifiMgr.getIPAddress().c_str());
        } else {
            Serial.println("[TEST] Still offline. Will retry next cycle.");
        }
    }
}
