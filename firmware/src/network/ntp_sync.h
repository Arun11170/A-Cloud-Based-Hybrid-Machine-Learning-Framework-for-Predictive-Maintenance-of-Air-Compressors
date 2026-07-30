#pragma once

/**
 * @file    network/ntp_sync.h
 * @brief   NTP Time Synchronisation and ISO-8601 UTC Timestamp Formatter
 *
 * Configures the ESP32's internal SNTP client via configTime().
 * Provides a validity guard (year > 2020) to detect the un-synced state.
 * Formats the current UTC time as the ISO-8601 string that Supabase
 * PostgREST and the Python backend expect for the created_at column:
 *
 *   "YYYY-MM-DDTHH:MM:SS.000Z"
 *
 * All NTP constants (servers, offsets, timeout) are in config.h.
 * Requires WiFi to be connected before begin() is called.
 */

#include <Arduino.h>
#include <time.h>
#include "../../config.h"

class NTPSync {
public:
    NTPSync();

    /**
     * Configure SNTP servers and wait up to NTP_SYNC_TIMEOUT_MS for the
     * first valid synchronisation.
     * Must be called (or re-called) after each WiFi connect / reconnect.
     *
     * @return true  if a valid UTC time was obtained.
     * @return false if the timeout elapsed before sync completed.
     */
    bool begin();

    /**
     * Check whether the system clock holds a valid post-epoch time.
     * Validity criterion: year > 2020 (guards against the un-synced
     * Unix-epoch-zero state and manufacturing-date timestamps).
     *
     * @return true if the clock is usable for telemetry timestamps.
     */
    bool isTimeValid() const;

    /**
     * Write the current UTC time as an ISO-8601 string.
     *
     * Format: "YYYY-MM-DDTHH:MM:SS.000Z"
     * Milliseconds are always "000" — the 2-second upload loop does not
     * require sub-second precision, and getLocalTime() has 1-second resolution.
     *
     * @param buf  Destination buffer (must be >= 25 bytes).
     * @param len  Size of buf.
     * @return true  if time is valid and the string was written.
     * @return false if isTimeValid() is false.
     */
    bool getISO8601UTC(char *buf, size_t len) const;
};
