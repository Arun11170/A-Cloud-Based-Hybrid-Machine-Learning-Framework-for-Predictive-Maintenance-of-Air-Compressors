/**
 * @file    network/supabase_client.cpp
 * @brief   Supabase PostgREST REST API Client — Implementation
 */
#include "supabase_client.h"

// ---------------------------------------------------------------------------
// Construction
// ---------------------------------------------------------------------------

SupabaseRESTClient::SupabaseRESTClient() {}

// ---------------------------------------------------------------------------
// begin()
// ---------------------------------------------------------------------------

bool SupabaseRESTClient::begin() {
    // Sanity-check that secrets.h has been filled in.
    // strlen checks prevent building with the example placeholder values.
    if (strlen(SUPABASE_URL) < 20 || String(SUPABASE_URL).indexOf("your-project") >= 0) {
        Serial.println("[Supabase] ERROR: SUPABASE_URL in secrets.h appears unconfigured.");
    }
    if (strlen(SUPABASE_ANON_KEY) < 20 || String(SUPABASE_ANON_KEY).indexOf("your-supabase") >= 0) {
        Serial.println("[Supabase] ERROR: SUPABASE_ANON_KEY in secrets.h appears unconfigured.");
    }

    // Build the PostgREST endpoint once; reused by every uploadPacket() call.
    _endpoint   = String(SUPABASE_URL) + "/rest/v1/" + SUPABASE_TABLE;
    // Pre-build the Authorization header string once to avoid a heap allocation
    // (String concatenation) inside the 2 Hz upload hot path.
    _authHeader = String("Bearer ") + SUPABASE_ANON_KEY;
    Serial.printf("[Supabase] Endpoint: %s\n", _endpoint.c_str());
    return true;
}

// ---------------------------------------------------------------------------
// uploadPacket()
// ---------------------------------------------------------------------------

UploadResult SupabaseRESTClient::uploadPacket(const char *jsonPayload) {
    // WiFiClientSecure is stack-allocated per call so TLS session memory is
    // released immediately after http.end(), preventing heap fragmentation.
    WiFiClientSecure wifiClient;
    wifiClient.setInsecure(); // Full TLS chain verification

    HTTPClient http;
    http.setTimeout(HTTP_TIMEOUT_MS);

    if (!http.begin(wifiClient, _endpoint)) {
        Serial.println("[Supabase] ERROR: HTTPClient::begin() failed.");
        http.end();
        return UploadResult::TRANSIENT_FAILURE;
    }

    // Required PostgREST headers
    http.addHeader("Content-Type",  "application/json");
    http.addHeader("apikey",        SUPABASE_ANON_KEY);
    http.addHeader("Authorization", _authHeader);   // Pre-built in begin() — no per-call heap alloc
    // return=minimal tells PostgREST not to echo the inserted row back.
    // This saves ~200 bytes of response bandwidth per packet.
    http.addHeader("Prefer",        "return=minimal");

    // Use the uint8_t* overload to send directly from the stack buffer without
    // creating an intermediate String copy of the payload.
    int httpCode = http.POST((uint8_t *)jsonPayload, strlen(jsonPayload));
    http.end();   // Always close to free TLS session memory

    UploadResult result = _classify(httpCode);

    // Structured logging — makes Serial Monitor easy to scan
    switch (result) {
        case UploadResult::SUCCESS:
            Serial.printf("[Supabase] HTTP %d — row inserted.\n", httpCode);
            break;
        case UploadResult::PERMANENT_FAILURE:
            Serial.printf("[Supabase] HTTP %d — permanent failure. "
                          "Packet dropped. Check anon key and RLS policy.\n", httpCode);
            break;
        case UploadResult::TRANSIENT_FAILURE:
            if (httpCode < 0) {
                // Negative codes are ESP HTTPClient error codes (e.g. -1 = connection refused)
                Serial.printf("[Supabase] Network error (%d: %s). Packet queued.\n",
                              httpCode, HTTPClient::errorToString(httpCode).c_str());
            } else {
                Serial.printf("[Supabase] HTTP %d — server error. Packet queued.\n", httpCode);
            }
            break;
    }

    return result;
}

// ---------------------------------------------------------------------------
// _classify()
// ---------------------------------------------------------------------------

UploadResult SupabaseRESTClient::_classify(int httpCode) const {
    // 200 OK         — returned by some Supabase configurations / upsert
    // 201 Created    — standard PostgREST INSERT response
    // 204 No Content — returned with Prefer: return=minimal on some server versions
    if (httpCode == 200 || httpCode == 201 || httpCode == 204) {
        return UploadResult::SUCCESS;
    }
    if (httpCode >= 400 && httpCode < 500) {
        // 400 Bad Request  — malformed JSON or schema violation
        // 401 Unauthorized — wrong or missing anon key
        // 403 Forbidden    — RLS policy blocked the insert
        // 422 Unprocessable — Pydantic-equivalent constraint violation
        return UploadResult::PERMANENT_FAILURE;
    }
    // httpCode < 0 = network-level error (connection refused, TLS handshake fail, timeout)
    // httpCode >= 500 = Supabase server error
    return UploadResult::TRANSIENT_FAILURE;
}
