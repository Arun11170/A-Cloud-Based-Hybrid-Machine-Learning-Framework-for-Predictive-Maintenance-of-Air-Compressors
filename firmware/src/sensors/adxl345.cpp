/**
 * @file    sensors/adxl345.cpp
 * @brief   ADXL345 3-Axis Accelerometer — Implementation
 */

#include "adxl345.h"

// ---------------------------------------------------------------------------
// Construction
// ---------------------------------------------------------------------------

ADXL345Sensor::ADXL345Sensor()
    : _accel(Adafruit_ADXL345_Unified(12345)),  // 12345 = arbitrary unique sensor ID
      _initialized(false)
{}

// ---------------------------------------------------------------------------
// begin()
// ---------------------------------------------------------------------------

bool ADXL345Sensor::begin() {
    if (!_accel.begin(ADXL345_I2C_ADDR)) {
        Serial.printf("[ADXL345] ERROR: Sensor not found at I2C address 0x%02X. "
                      "Check SDA/SCL wiring and ALT ADDRESS pin state.\n",
                      ADXL345_I2C_ADDR);
        _initialized = false;
        return false;
    }

    // Set full-scale measurement range (defined in config.h)
    _accel.setRange(ADXL345_FS_RANGE);

    // Read back the effective data rate for logging.
    // adxl345_dataRate_t is an enum code, not an Hz value — convert via LUT.
    // Index 0 = ADXL345_DATARATE_0_10_HZ (0.1 Hz), ... index 12 = ADXL345_DATARATE_3200_HZ.
    static const uint16_t RATE_HZ_LUT[] = {
        0,    // 0x00 = 0.10 Hz (printed as 0 — sub-1 Hz, irrelevant for this application)
        0,    // 0x01 = 0.20 Hz
        0,    // 0x02 = 0.39 Hz
        1,    // 0x03 = 0.78 Hz
        2,    // 0x04 = 1.56 Hz
        3,    // 0x05 = 3.13 Hz
        6,    // 0x06 = 6.25 Hz
        13,   // 0x07 = 12.5 Hz
        25,   // 0x08 = 25 Hz
        50,   // 0x09 = 50 Hz
        100,  // 0x0A = 100 Hz  (power-on default)
        200,  // 0x0B = 200 Hz
        400,  // 0x0C = 400 Hz
        800,  // 0x0D = 800 Hz
        1600, // 0x0E = 1600 Hz
        3200  // 0x0F = 3200 Hz
    };
    dataRate_t rateCode = _accel.getDataRate();
    uint16_t rateHz = ((uint8_t)rateCode < 16) ? RATE_HZ_LUT[(uint8_t)rateCode] : 0;
    Serial.printf("[ADXL345] OK. I2C 0x%02X. Range: ±16 g. Data rate: %u Hz.\n",
                  ADXL345_I2C_ADDR, rateHz);

    _initialized = true;
    return true;
}

// ---------------------------------------------------------------------------
// readAcceleration()
// ---------------------------------------------------------------------------

bool ADXL345Sensor::readAcceleration(float &x, float &y, float &z) {
    if (!_initialized) {
        Serial.println("[ADXL345] WARN: readAcceleration() called before begin().");
        return false;
    }

    sensors_event_t event;
    // getEvent() returns acceleration in m/s² (Adafruit Unified Sensor standard).
    // The library multiplies raw ADC counts by SENSORS_GRAVITY_STANDARD (9.80665)
    // before returning, so no conversion is needed here.
    if (!_accel.getEvent(&event)) {
        Serial.println("[ADXL345] ERROR: getEvent() failed. Sensor may have reset.");
        return false;
    }

    float rx = event.acceleration.x;
    float ry = event.acceleration.y;
    float rz = event.acceleration.z;

    // Range check mirrors api/schemas.py → TelemetrySample.acc_x/y/z
    // ±16 g ≈ ±156.9 m/s²; backend limit is ±200 m/s² — well within range.
    if (!_inRange(rx) || !_inRange(ry) || !_inRange(rz)) {
        Serial.printf("[ADXL345] WARN: Out-of-range reading: "
                      "x=%.4f  y=%.4f  z=%.4f  (limit ±%.0f m/s²)\n",
                      rx, ry, rz, ACC_MAX);
        return false;
    }

    x = rx;
    y = ry;
    z = rz;
    return true;
}
