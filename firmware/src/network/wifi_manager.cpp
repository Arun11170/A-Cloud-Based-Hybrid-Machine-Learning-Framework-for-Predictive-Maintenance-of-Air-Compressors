/**
 * @file    network/wifi_manager.cpp
 * @brief   WiFi Connection Lifecycle Manager — Implementation
 */

#include "wifi_manager.h"

// ---------------------------------------------------------------------------
// Construction
// ---------------------------------------------------------------------------

WiFiConnectionManager::WiFiConnectionManager()
    : _lastReconnectAttemptMs(0),
      _reconnectDelayMs(BACKOFF_MIN_MS)
{}

// ---------------------------------------------------------------------------
// begin() — called once from setup()
// ---------------------------------------------------------------------------

bool WiFiConnectionManager::begin() {
    _reconnectDelayMs = BACKOFF_MIN_MS;   // Reset exponential backoff on explicit begin()
    WiFi.mode(WIFI_STA);
    WiFi.setHostname("AirCompressorAI-ESP32");

    // Persist WiFi config across reboots (stored in NVS by the SDK)
    WiFi.setAutoReconnect(true);
    WiFi.persistent(true);

    Serial.printf("[WiFi] Connecting to SSID: %s\n", WIFI_SSID);
    WiFi.begin(WIFI_SSID, WIFI_PASSWORD);

    bool connected = _waitForConnection(WIFI_CONNECT_TIMEOUT_MS);
    if (connected) {
        Serial.printf("[WiFi] Connected. IP: %s  RSSI: %d dBm\n",
                      WiFi.localIP().toString().c_str(), WiFi.RSSI());
    } else {
        Serial.printf("[WiFi] WARN: Could not connect within %d ms. "
                      "Entering offline mode.\n", WIFI_CONNECT_TIMEOUT_MS);
    }
    return connected;
}

// ---------------------------------------------------------------------------
// reconnect() — called from loop() when isConnected() is false
// ---------------------------------------------------------------------------

bool WiFiConnectionManager::reconnect() {
    uint32_t now = millis();

    // Respect backoff — do not hammer the AP
    if (now - _lastReconnectAttemptMs < _reconnectDelayMs) {
        return false;
    }
    _lastReconnectAttemptMs = now;

    Serial.println("[WiFi] Attempting reconnect...");

    // Full disconnect before reconnect to clear stale state in the SDK
    WiFi.disconnect(false);   // false = keep credentials
    delay(100);
    WiFi.begin(WIFI_SSID, WIFI_PASSWORD);

    // Give the link 5 seconds to come up before returning control to loop()
    bool connected = _waitForConnection(5000);

    if (connected) {
        _reconnectDelayMs = BACKOFF_MIN_MS;   // Reset backoff on successful reconnect
        Serial.printf("[WiFi] Reconnected. IP: %s  RSSI: %d dBm\n",
                      WiFi.localIP().toString().c_str(), WiFi.RSSI());
    } else {
        // Double the backoff interval, capped at BACKOFF_MAX_MS
        _reconnectDelayMs = min(_reconnectDelayMs * 2, BACKOFF_MAX_MS);
        Serial.printf("[WiFi] Reconnect failed. Next attempt in %u ms.\n", _reconnectDelayMs);
    }
    return connected;
}

// ---------------------------------------------------------------------------
// isConnected()
// ---------------------------------------------------------------------------

bool WiFiConnectionManager::isConnected() const {
    return WiFi.status() == WL_CONNECTED;
}

// ---------------------------------------------------------------------------
// getIPAddress()
// ---------------------------------------------------------------------------

String WiFiConnectionManager::getIPAddress() const {
    if (!isConnected()) return "";
    return WiFi.localIP().toString();
}

// ---------------------------------------------------------------------------
// _waitForConnection() — shared polling loop
// ---------------------------------------------------------------------------

bool WiFiConnectionManager::_waitForConnection(uint32_t timeoutMs) {
    uint32_t start = millis();
    while (WiFi.status() != WL_CONNECTED) {
        if (millis() - start >= timeoutMs) {
            Serial.println();   // Terminate the dot-progress line before returning
            return false;
        }
        delay(200);
        Serial.print(".");
    }
    Serial.println();   // Always terminate the dot-progress line (even on instant connect)
    return true;
}
