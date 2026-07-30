#pragma once

/**
 * @file    sensors/ds18b20.h
 * @brief   DS18B20 Digital Temperature Sensor Driver
 *
 * Wraps the DallasTemperature library (OneWire protocol).
 * Applies range validation against the backend TelemetrySample
 * constraints defined in api/schemas.py:
 *   temperature: ge=-55.0, le=125.0  (°C)
 */

#include <Arduino.h>
#include <OneWire.h>
#include <DallasTemperature.h>
#include "../../config.h"

class DS18B20Sensor {
public:
    DS18B20Sensor();

    /**
     * Initialise the OneWire bus and detect the first DS18B20 sensor.
     * Sets resolution to DS18B20_RESOLUTION (config.h).
     *
     * @return true  if at least one sensor was detected.
     * @return false if no sensor found — caller should halt or skip.
     */
    bool begin();

    /**
     * Trigger a temperature conversion and read the result.
     * Retries up to DS18B20_READ_RETRIES times on error.
     * Validates output against TEMP_MIN / TEMP_MAX (config.h).
     *
     * @param[out] tempC  Temperature in °C on success.
     * @return true   if a valid, in-range reading was obtained.
     * @return false  if all retries failed or value is out of range.
     */
    bool readTemperature(float &tempC);

    /** @return true if begin() succeeded. */
    bool isPresent() const { return _initialized; }

private:
    OneWire           _oneWire;
    DallasTemperature _sensors;
    bool              _initialized;
};
