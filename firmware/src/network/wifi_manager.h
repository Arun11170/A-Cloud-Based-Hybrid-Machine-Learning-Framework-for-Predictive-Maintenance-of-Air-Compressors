#pragma once

/**
 * @file    network/wifi_manager.h
 * @brief   WiFi Connection Lifecycle Manager
 *
 * Handles:
 *   - Initial connection at startup (blocking, up to WIFI_CONNECT_TIMEOUT_MS)
 *   - Per-loop reconnect attempts with WIFI_RECONNECT_DELAY_MS backoff
 *   - IP / RSSI logging
 *
 * Credentials are read from secrets.h (WIFI_SSID, WIFI_PASSWORD).
 * All timeout constants come from config.h.
 */

#include <Arduino.h>
#include <WiFi.h>
#include "../../config.h"
#include "../../secrets.h"

class WiFiConnectionManager {
public:
    WiFiConnectionManager();

    /**
     * Attempt initial WiFi connection at startup.
     * Blocks up to WIFI_CONNECT_TIMEOUT_MS milliseconds.
     *
     * @return true  if connected within the timeout window.
     * @return false if timeout elapsed — caller should enter offline mode.
     */
    bool begin();

    /**
     * Attempt one reconnect cycle with exponential backoff.
     * The backoff interval starts at BACKOFF_MIN_MS (2 s) and doubles on each
     * failure up to BACKOFF_MAX_MS (60 s).  It resets to BACKOFF_MIN_MS on
     * a successful connection.  Returns false immediately if called before the
     * current backoff window has elapsed.
     * Should be called from loop() whenever isConnected() is false.
     *
     * @return true if WiFi link is active after this call.
     */
    bool reconnect();

    /** @return true if the WiFi link is currently active. */
    bool isConnected() const;

    /** @return Current IPv4 address as a string, or "" if disconnected. */
    String getIPAddress() const;

private:
    uint32_t _lastReconnectAttemptMs;
    uint32_t _reconnectDelayMs;   ///< Current backoff interval (doubles on each failure, resets on success)

    static constexpr uint32_t BACKOFF_MIN_MS = 2000;   ///< 2 s minimum backoff
    static constexpr uint32_t BACKOFF_MAX_MS = 60000;  ///< 60 s maximum backoff

    /** Shared connection attempt logic used by both begin() and reconnect(). */
    bool _waitForConnection(uint32_t timeoutMs);
};
