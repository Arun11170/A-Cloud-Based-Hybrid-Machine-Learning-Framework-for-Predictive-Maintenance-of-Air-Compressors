#pragma once

/**
 * @file    sensors/adxl345.h
 * @brief   ADXL345 3-Axis Accelerometer Driver (I2C)
 *
 * Wraps the Adafruit_ADXL345_Unified library (Adafruit Unified Sensor).
 * The library already returns acceleration in m/s² (it multiplies raw
 * counts by SENSORS_GRAVITY_STANDARD = 9.80665 internally), so no
 * unit conversion is needed here.
 *
 * Output is validated against the backend TelemetrySample constraints
 * defined in api/schemas.py:
 *   acc_x, acc_y, acc_z: ge=-200.0, le=200.0  (m/s²)
 *
 * Hardware: ADXL345 I2C address configured via ADXL345_I2C_ADDR (config.h).
 *   0x53 — ALT ADDRESS pin LOW  (default)
 *   0x1D — ALT ADDRESS pin HIGH
 * ESP32 I2C default pins: SDA = GPIO 21, SCL = GPIO 22.
 */

#include <Arduino.h>
#include <Adafruit_ADXL345_U.h>
#include "../../config.h"

class ADXL345Sensor {
public:
    ADXL345Sensor();

    /**
     * Initialise the ADXL345 over I2C.
     * Sets full-scale range to ADXL345_FS_RANGE (config.h) = ±16 g.
     *
     * @return true  if the chip responded and was configured successfully.
     * @return false if chip was not found at the configured I2C address.
     */
    bool begin();

    /**
     * Read one acceleration sample.
     * The Adafruit library returns acceleration in m/s² directly.
     * Validates each axis against ACC_MIN / ACC_MAX (config.h).
     *
     * @param[out] x  X-axis acceleration in m/s².
     * @param[out] y  Y-axis acceleration in m/s².
     * @param[out] z  Z-axis acceleration in m/s².
     * @return true  if all three axes are valid and within bounds.
     * @return false if sensor read failed or any axis is out of range.
     */
    bool readAcceleration(float &x, float &y, float &z);

    /** @return true if begin() succeeded. */
    bool isPresent() const { return _initialized; }

private:
    Adafruit_ADXL345_Unified _accel;
    bool                     _initialized;

    bool _inRange(float v) const { return (v >= ACC_MIN && v <= ACC_MAX); }
};
