#pragma once

// -----------------------------------------------------------------------
// Compile-time integer → string literal conversion
// Used to embed GPIO pin numbers in string literals (e.g. blinkHalt).
// Requires two macros: outer expands the argument, inner stringifies it.
// AC_STRINGIFY is project-namespaced to avoid collision with newlib
// internal _STRINGIFY used by some ESP-IDF / toolchain headers.
// -----------------------------------------------------------------------
#define AC_STRINGIFY(x)  #x
#define TOSTRING(x)      AC_STRINGIFY(x)

// ================================================================
// AirCompressorAI ESP32 Firmware — Non-Sensitive Configuration
// ================================================================
// This file contains ONLY hardware pin assignments, timing
// constants, and operational parameters.
//
// WiFi credentials and Supabase secrets belong in secrets.h
// (which is git-ignored).
//
// The backend schema (api/schemas.py) defines the legal value
// ranges replicated below as validation bounds.
// ================================================================

// --- Firmware identity --------------------------------------------------
#define FIRMWARE_VERSION          "1.0.0"

// --- On-board LED (error blink on fatal sensor init failure) -----------
#ifndef LED_BUILTIN
#  define LED_BUILTIN              2
#endif

// -----------------------------------------------------------------------
// Sensor — DS18B20 (OneWire digital temperature)
// -----------------------------------------------------------------------
// Default data pin: GPIO 4.  Change here only — referenced everywhere.
#define DS18B20_PIN               4

// Resolution: 9..12 bits.  12-bit = 750 ms conversion, 0.0625 °C step.
// Lower resolution reduces blocking time but degrades precision.
#define DS18B20_RESOLUTION        12

// Retry count before marking a read as failed and skipping the cycle.
#define DS18B20_READ_RETRIES      3

// -----------------------------------------------------------------------
// Sensor — ADXL345 (I2C 3-axis accelerometer)
// -----------------------------------------------------------------------
// I2C address: 0x53 when ALT ADDRESS pin is LOW (default hardware config).
//              0x1D when ALT ADDRESS pin is HIGH.
// Change this constant only — all driver code uses it.
#define ADXL345_I2C_ADDR          0x53

// Full-scale measurement range.  ±16 g is the maximum ADXL345 range.
// Backend schema accepts ±200 m/s²; ±16 g ≈ ±156.9 m/s² (within bounds).
#define ADXL345_FS_RANGE          ADXL345_RANGE_16_G

// ESP32 hardware I2C default pins used by Wire (no define needed):
//   SDA = GPIO 21  |  SCL = GPIO 22

// -----------------------------------------------------------------------
// Upload timing
// -----------------------------------------------------------------------
// Sample + upload period.  At 2 000 ms: ~50 rows in ~100 s → first window.
#define UPLOAD_INTERVAL_MS        2000

// Maximum duration for one HTTPS POST before it is considered failed.
#define HTTP_TIMEOUT_MS           8000

// -----------------------------------------------------------------------
// WiFi
// -----------------------------------------------------------------------
// Total time to wait for initial connection before entering offline mode.
#define WIFI_CONNECT_TIMEOUT_MS   15000

// Delay between reconnect attempts while offline (avoids hammering AP).
#define WIFI_RECONNECT_DELAY_MS   2000

// -----------------------------------------------------------------------
// NTP (all offsets zero — firmware operates in UTC)
// -----------------------------------------------------------------------
#define NTP_SERVER_1              "pool.ntp.org"
#define NTP_SERVER_2              "time.nist.gov"
#define NTP_GMT_OFFSET_SEC        0     // UTC — no offset
#define NTP_DST_OFFSET_SEC        0     // No daylight saving
#define NTP_SYNC_TIMEOUT_MS       30000 // Max wait for first valid sync

// -----------------------------------------------------------------------
// Supabase
// -----------------------------------------------------------------------
// Table name must match the deployed backend (preprocessing/fetcher.py).
#define SUPABASE_TABLE            "sensor_data"

// -----------------------------------------------------------------------
// Offline queue (LittleFS flash storage)
// -----------------------------------------------------------------------
// Capacity: 500 packets × 2 000 ms ≈ 16.7 minutes of offline buffering.
// When full, new packets are dropped (newest-drop policy — old data is
// more likely to already be inside an in-flight InferenceService window).
#define MAX_QUEUE_SIZE            500

// LittleFS paths
#define QUEUE_DIR                 "/queue"
#define QUEUE_META_FILE           "/qmeta.bin"

// Magic sentinel written into the metadata file to detect corruption.
#define QUEUE_META_MAGIC          0xACC01A01UL

// -----------------------------------------------------------------------
// Payload validation bounds
// -----------------------------------------------------------------------
// These mirror the Pydantic field_validator constraints in api/schemas.py
// (TelemetrySample). Values outside these bounds are dropped before upload.
#define TEMP_MIN                  -55.0f   // DS18B20 lower limit (°C)
#define TEMP_MAX                  125.0f   // DS18B20 upper limit (°C)
#define ACC_MIN                   -200.0f  // Backend lower bound (m/s²)
#define ACC_MAX                   200.0f   // Backend upper bound (m/s²)

// -----------------------------------------------------------------------
// Hardware Watchdog Timer
// -----------------------------------------------------------------------
// Normal loop cycle: ≤ UPLOAD_INTERVAL_MS (2 s).
// Timeout 30 s provides 15× margin.  On trigger: full reboot → setup().
#define WATCHDOG_TIMEOUT_SEC      30
