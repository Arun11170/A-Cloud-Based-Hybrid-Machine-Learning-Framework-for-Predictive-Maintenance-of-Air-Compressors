/**
 * @file    network/ntp_sync.cpp
 * @brief   NTP Time Synchronisation — Implementation
 */

#include "ntp_sync.h"
#include <esp_task_wdt.h>

// ---------------------------------------------------------------------------
// ESP-IDF SNTP Override
// ---------------------------------------------------------------------------
// The ESP-IDF SNTP client defaults to a 1-hour backoff if the initial DNS
// resolution fails (which commonly happens if configTime is called the exact
// millisecond WiFi connects). Overriding this weak function forces the client
// to retry every 15 seconds, ensuring it recovers within our 30s timeout.
extern "C" uint32_t sntp_update_delay_MS_rfc_not_less_than_15000() {
    return 15000;
}

// ---------------------------------------------------------------------------
// Construction
// ---------------------------------------------------------------------------

NTPSync::NTPSync() {}

// ---------------------------------------------------------------------------
// begin()
// ---------------------------------------------------------------------------

bool NTPSync::begin() {
    static bool configured = false;
    if (!configured) {
        Serial.printf("[NTP] Configuring SNTP: %s, %s  (UTC, no DST)\n",
                      NTP_SERVER_1, NTP_SERVER_2);

        // configTime sets the ESP32 SNTP client with the given offsets and servers.
        // GMT offset = 0, DST offset = 0 → pure UTC, matching the backend's
        // datetime.now(timezone.utc) timestamps in api/schemas.py.
        configTime(NTP_GMT_OFFSET_SEC, NTP_DST_OFFSET_SEC, NTP_SERVER_1, NTP_SERVER_2);
        configured = true;
    }

    Serial.print("[NTP] Waiting for sync");
    uint32_t start = millis();
    while (!isTimeValid()) {
        if (millis() - start >= (uint32_t)NTP_SYNC_TIMEOUT_MS) {
            Serial.println();
            Serial.printf("[NTP] ERROR: No response within %d ms. "
                          "Cycles will be skipped until time is valid.\n",
                          NTP_SYNC_TIMEOUT_MS);
            return false;
        }
        delay(200);
        Serial.print(".");
        esp_task_wdt_reset(); // Feed watchdog during long sync waits
    }
    Serial.println();

    char ts[25];
    getISO8601UTC(ts, sizeof(ts));
    Serial.printf("[NTP] Synced. Current UTC: %s\n", ts);
    return true;
}

// ---------------------------------------------------------------------------
// isTimeValid()
// ---------------------------------------------------------------------------

bool NTPSync::isTimeValid() const {
    struct tm timeinfo;
    // Third argument (0) = no blocking wait inside getLocalTime itself.
    if (!getLocalTime(&timeinfo, 0)) return false;
    // Accept time only if year is plausibly post-release (> 2020).
    return (timeinfo.tm_year + 1900) > 2020;
}

// ---------------------------------------------------------------------------
// getISO8601UTC()
// ---------------------------------------------------------------------------

bool NTPSync::getISO8601UTC(char *buf, size_t len) const {
    if (buf == nullptr || len < 25) return false;
    if (!isTimeValid()) return false;

    struct tm timeinfo;
    if (!getLocalTime(&timeinfo, 0)) return false;

    // "YYYY-MM-DDTHH:MM:SS.000Z"  (25 bytes including '\0')
    // .000 = millisecond placeholder — sensor loop runs at 2-second granularity.
    // Backend pd.to_datetime() and PostgreSQL timestamptz both parse this format.
    snprintf(buf, len, "%04d-%02d-%02dT%02d:%02d:%02d.000Z",
             timeinfo.tm_year + 1900,
             timeinfo.tm_mon  + 1,     // tm_mon is 0-indexed
             timeinfo.tm_mday,
             timeinfo.tm_hour,
             timeinfo.tm_min,
             timeinfo.tm_sec);
    return true;
}
