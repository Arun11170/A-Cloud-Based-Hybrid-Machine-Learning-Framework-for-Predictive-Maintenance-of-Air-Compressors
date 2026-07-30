#pragma once

/**
 * @file    network/supabase_client.h
 * @brief   Supabase PostgREST REST API Client
 *
 * Sends individual telemetry JSON payloads to the Supabase sensor_data
 * table via verified HTTPS POST.
 *
 * TLS verification: Uses the ISRG Root X1 root CA certificate defined in
 * certs.h.  If your Supabase project uses a different root CA, update certs.h.
 *
 * Each uploadPacket() call opens a new TLS connection, sends the POST, and
 * closes the connection immediately.  No persistent session is maintained —
 * this keeps heap fragmentation at zero and avoids stale-socket problems
 * across the multi-minute gap between upload cycles.
 *
 * Endpoint constructed at begin():
 *   {SUPABASE_URL}/rest/v1/{SUPABASE_TABLE}
 *
 * Required PostgREST headers:
 *   apikey        : SUPABASE_ANON_KEY
 *   Authorization : Bearer SUPABASE_ANON_KEY
 *   Content-Type  : application/json
 *   Prefer        : return=minimal  (suppresses response body — saves bandwidth)
 *
 * HTTP response classification:
 *   200, 201, 204 → SUCCESS           (row inserted; exact code depends on Supabase version)
 *   4xx           → PERMANENT_FAILURE (bad credentials or schema — drop packet)
 *   5xx / error   → TRANSIENT_FAILURE (server issue — enqueue for retry)
 */

#include <Arduino.h>
#include <WiFiClientSecure.h>
#include <HTTPClient.h>
#include "../../config.h"
#include "../../secrets.h"
#include "../../certs.h"

// ---------------------------------------------------------------------------
// Upload result — returned to main loop to decide drop vs. enqueue
// ---------------------------------------------------------------------------
enum class UploadResult : uint8_t {
    SUCCESS,            ///< HTTP 200, 201, or 204 — row accepted by Supabase.
    PERMANENT_FAILURE,  ///< HTTP 4xx — bad key or malformed payload. Drop.
    TRANSIENT_FAILURE   ///< HTTP 5xx or network error. Enqueue for retry.
};

// ---------------------------------------------------------------------------
// Client class
// ---------------------------------------------------------------------------
class SupabaseRESTClient {
public:
    SupabaseRESTClient();

    /**
     * Build and log the target endpoint URL.
     * Validates that SUPABASE_URL and SUPABASE_ANON_KEY are non-trivially set.
     * Does NOT open a network connection (connection is per-packet).
     *
     * @return true always (validation errors are logged but non-fatal here).
     */
    bool begin();

    /**
     * POST a JSON payload to the Supabase sensor_data table.
     *
     * Expected payload keys (backend TelemetrySample schema):
     *   temperature, acc_x, acc_y, acc_z, created_at
     *
     * @param jsonPayload  Null-terminated JSON string.
     * @return UploadResult — SUCCESS, PERMANENT_FAILURE, or TRANSIENT_FAILURE.
     */
    UploadResult uploadPacket(const char *jsonPayload);

private:
    String _endpoint;    ///< Full PostgREST URL, built once in begin().
    String _authHeader;  ///< "Bearer <anon-key>", built once in begin() to avoid per-call heap alloc.

    /** Map HTTP status code to UploadResult. */
    UploadResult _classify(int httpCode) const;
};
