/**
 * @file    watchdog/watchdog.cpp
 * @brief   ESP32 Hardware Task Watchdog Timer — Implementation
 *
 * Targets ESP32 Arduino Core 3.x (ESP-IDF 5.x).
 * See watchdog.h for a one-line adaptation guide for Core 2.x.
 */

#include "watchdog.h"

// ---------------------------------------------------------------------------
// Construction
// ---------------------------------------------------------------------------

HardwareWatchdog::HardwareWatchdog()
    : _armed(false)
{}

// ---------------------------------------------------------------------------
// begin()
// ---------------------------------------------------------------------------

bool HardwareWatchdog::begin(uint32_t timeoutSec) {
    // Arduino Core 2.x (ESP-IDF 4.4) uses the simpler esp_task_wdt_init API.
    // The true parameter indicates that a timeout should trigger a panic (reboot).
    esp_err_t err = esp_task_wdt_init(timeoutSec, true);

    if (err != ESP_OK) {
        Serial.printf("[WDT] ERROR: Could not configure watchdog: %s. "
                      "Loop hangs will NOT trigger a reboot.\n",
                      esp_err_to_name(err));
        _armed = false;
        return false;
    }

    // Subscribe the current (loop) task to the watchdog.
    // ESP_ERR_INVALID_ARG means it was already subscribed — safe to ignore.
    err = esp_task_wdt_add(NULL);
    if (err != ESP_OK && err != ESP_ERR_INVALID_ARG) {
        Serial.printf("[WDT] WARN: Could not subscribe loop task: %s\n",
                      esp_err_to_name(err));
    }

    Serial.printf("[WDT] Armed. Reboot threshold: %u s. "
                  "Loop must call feed() every cycle.\n", timeoutSec);
    _armed = true;
    return true;
}

// ---------------------------------------------------------------------------
// feed()
// ---------------------------------------------------------------------------

void HardwareWatchdog::feed() {
    if (_armed) {
        esp_task_wdt_reset();
    }
}
