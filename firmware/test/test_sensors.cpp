/**
 * @file    test/test_sensors.cpp
 * @brief   Manual Test Harness — DS18B20 + ADXL345 Sensor Readings
 *
 * Build & flash with:
 *   pio run -e test_sensors -t upload
 *   pio device monitor
 *
 * -----------------------------------------------------------------------
 * PASS CRITERIA (sensor at rest on a flat surface, ~25 °C room temp)
 * -----------------------------------------------------------------------
 *   DS18B20 temperature : 15 – 40 °C
 *   ADXL345 acc_z       : ~9.81 m/s²  (1 g pointing down)
 *   ADXL345 acc_x/y     : < ±0.5 m/s² (sensor flat, minimal tilt)
 *   No error messages for 10+ consecutive cycles
 *
 * -----------------------------------------------------------------------
 * FAILURE INJECTION
 * -----------------------------------------------------------------------
 *   Unplug DS18B20 data wire  → "[DS18B20] ERROR" / DEVICE_DISCONNECTED
 *   Unplug ADXL345 SDA wire   → "[ADXL345] ERROR: Sensor not found"
 *   Tilt board to 90°         → acc_z drops, acc_x or acc_y rises ~9.81
 */

#include <Arduino.h>
#include "../src/sensors/ds18b20.h"
#include "../src/sensors/adxl345.h"

static DS18B20Sensor ds18b20;
static ADXL345Sensor adxl345;
static uint32_t      cycle = 0;

void setup() {
    Serial.begin(115200);
    delay(500);
    Serial.println("================================================");
    Serial.println("  TEST: Sensor Readings");
    Serial.println("================================================");

    bool ds_ok  = ds18b20.begin();
    bool acc_ok = adxl345.begin();

    if (!ds_ok)  Serial.println("[TEST] FAIL: DS18B20 not found. Check GPIO & pull-up.");
    if (!acc_ok) Serial.println("[TEST] FAIL: ADXL345 not found. Check I2C wiring.");

    if (!ds_ok || !acc_ok) {
        Serial.println("[TEST] One or more sensors failed init. Readings will show errors.");
    }
    Serial.println("[TEST] Starting read loop...\n");
}

void loop() {
    float temp = 0.0f;
    float x = 0.0f, y = 0.0f, z = 0.0f;

    Serial.printf("---- Cycle %u ----\n", ++cycle);

    // DS18B20
    if (ds18b20.readTemperature(temp)) {
        Serial.printf("  DS18B20  temperature : %.4f °C  %s\n",
                      temp,
                      (temp >= 15.0f && temp <= 40.0f) ? "[PASS]" : "[WARN: unusual value]");
    } else {
        Serial.println("  DS18B20  temperature : [FAIL — read error]");
    }

    // ADXL345
    if (adxl345.readAcceleration(x, y, z)) {
        bool z_ok = (z >= 8.0f && z <= 11.5f);   // 1 g ± ~17 %
        bool xy_ok = (fabsf(x) < 2.0f && fabsf(y) < 2.0f);
        Serial.printf("  ADXL345  acc_x : %8.4f m/s²  %s\n", x, xy_ok ? "" : "[WARN: high]");
        Serial.printf("  ADXL345  acc_y : %8.4f m/s²\n", y);
        Serial.printf("  ADXL345  acc_z : %8.4f m/s²  %s\n", z, z_ok ? "[PASS]" : "[WARN: not ~9.81]");
    } else {
        Serial.println("  ADXL345  : [FAIL — read error]");
    }

    Serial.println();
    delay(UPLOAD_INTERVAL_MS);
}
