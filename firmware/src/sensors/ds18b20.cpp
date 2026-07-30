/**
 * @file    sensors/ds18b20.cpp
 * @brief   DS18B20 Digital Temperature Sensor — Implementation
 */

#include "ds18b20.h"
#include <esp_task_wdt.h>   // PATCH 7: watchdog feed inside blocking retry loop

// ---------------------------------------------------------------------------
// Construction
// ---------------------------------------------------------------------------

DS18B20Sensor::DS18B20Sensor()
    : _oneWire(DS18B20_PIN),
      _sensors(&_oneWire),
      _initialized(false)
{}

// ---------------------------------------------------------------------------
// begin()
// ---------------------------------------------------------------------------

bool DS18B20Sensor::begin() {
    _sensors.begin();

    uint8_t count = _sensors.getDeviceCount();
    if (count == 0) {
        Serial.printf("[DS18B20] ERROR: No sensors detected on GPIO %d. "
                      "Check OneWire wiring and 4.7 kΩ pull-up.\n", DS18B20_PIN);
        _initialized = false;
        return false;
    }

    // Set resolution on every device on the bus (we use index 0).
    _sensors.setResolution(DS18B20_RESOLUTION);
    // Blocking conversion mode: requestTemperatures() waits for result.
    _sensors.setWaitForConversion(true);

    Serial.printf("[DS18B20] OK. %u sensor(s) found on GPIO %d. "
                  "Resolution: %d-bit (%.4f °C step).\n",
                  count, DS18B20_PIN, DS18B20_RESOLUTION,
                  (float)(1 << (DS18B20_RESOLUTION - 9)) / 16.0f);

    _initialized = true;
    return true;
}

// ---------------------------------------------------------------------------
// readTemperature()
// ---------------------------------------------------------------------------

bool DS18B20Sensor::readTemperature(float &tempC) {
    if (!_initialized) {
        Serial.println("[DS18B20] WARN: readTemperature() called before begin().");
        return false;
    }

    for (int attempt = 1; attempt <= DS18B20_READ_RETRIES; ++attempt) {
        esp_task_wdt_reset();   // Feed watchdog: each conversion blocks up to 750 ms
        _sensors.requestTemperatures();   // Triggers conversion (blocks for ~750 ms at 12-bit)
        float raw = _sensors.getTempCByIndex(0);

        // DEVICE_DISCONNECTED_C is returned when the sensor is physically absent.
        if (raw == DEVICE_DISCONNECTED_C) {
            Serial.printf("[DS18B20] WARN: Attempt %d/%d — device disconnected or CRC error.\n",
                          attempt, DS18B20_READ_RETRIES);
            delay(50);
            continue;
        }

        // Range check mirrors api/schemas.py → TelemetrySample.temperature
        if (raw < TEMP_MIN || raw > TEMP_MAX) {
            Serial.printf("[DS18B20] WARN: Attempt %d/%d — value %.4f °C out of "
                          "backend range [%.1f, %.1f].\n",
                          attempt, DS18B20_READ_RETRIES, raw, TEMP_MIN, TEMP_MAX);
            delay(50);
            continue;
        }

        tempC = raw;
        return true;
    }

    Serial.printf("[DS18B20] ERROR: All %d read attempt(s) failed.\n", DS18B20_READ_RETRIES);
    return false;
}
