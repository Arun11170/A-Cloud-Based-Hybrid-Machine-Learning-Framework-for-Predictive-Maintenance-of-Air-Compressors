#pragma once

/**
 * @file    watchdog/watchdog.h
 * @brief   ESP32 Hardware Task Watchdog Timer (TWDT) Wrapper
 *
 * Arms the ESP32 Task Watchdog Timer for the main Arduino loop task.
 * If feed() is not called within WATCHDOG_TIMEOUT_SEC seconds, the
 * hardware resets the chip — setup() then runs again, reconnecting WiFi,
 * re-mounting LittleFS, and resuming telemetry automatically.
 *
 * This is the primary recovery mechanism for:
 *   - Blocked HTTPS handshake (TLS negotiation stall)
 *   - I2C bus lockup (sensor stops responding mid-read)
 *   - LittleFS flash I/O stall
 *   - Any other unexpected infinite block
 *
 * API compatibility:
 *   Targets ESP32 Arduino Core 3.x / ESP-IDF 5.x.
 *   The esp_task_wdt_config_t struct and esp_task_wdt_reconfigure()
 *   are ESP-IDF 5.x additions.  If you are using Arduino Core 2.x
 *   (ESP-IDF 4.x), replace begin() with:
 *     esp_task_wdt_init(timeoutSec, true);
 *     esp_task_wdt_add(NULL);
 *
 * Usage:
 *   watchdog.begin(WATCHDOG_TIMEOUT_SEC);   // in setup(), first line
 *   watchdog.feed();                         // at top of loop()
 */

#include <Arduino.h>
#include <esp_task_wdt.h>
#include "../../config.h"

class HardwareWatchdog {
public:
    HardwareWatchdog();

    /**
     * Configure and arm the Task Watchdog Timer for the current task.
     * Triggers a panic + reboot if feed() is not called within timeoutSec.
     *
     * @param timeoutSec  Reboot threshold in seconds (default: WATCHDOG_TIMEOUT_SEC).
     * @return true  if the watchdog was armed successfully.
     * @return false on ESP-IDF configuration error (logged; non-fatal).
     */
    bool begin(uint32_t timeoutSec = WATCHDOG_TIMEOUT_SEC);

    /**
     * Reset the watchdog timer — "I'm alive" keep-alive call.
     * Must be invoked at least once per timeoutSec seconds.
     * Place unconditionally at the very top of loop().
     */
    void feed();

private:
    bool _armed;
};
