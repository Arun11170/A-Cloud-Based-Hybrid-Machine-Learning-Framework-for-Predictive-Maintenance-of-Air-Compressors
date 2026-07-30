#pragma once

// ================================================================
// AirCompressorAI ESP32 Firmware — Supabase TLS Root Certificate
// ================================================================
//
// Contains the ISRG Root X1 certificate (Let's Encrypt root CA).
// Supabase projects on *.supabase.co commonly chain to this root.
//
// ----------------------------------------------------------------
// HOW TO VERIFY THE CERTIFICATE CHAIN FOR YOUR PROJECT
// ----------------------------------------------------------------
// Run the following command and look at the last certificate
// in the chain (the root CA):
//
//   openssl s_client \
//     -connect <your-project-ref>.supabase.co:443 \
//     -showcerts </dev/null 2>/dev/null \
//   | awk '/-----BEGIN/,/-----END/' \
//   | tail -n +$((...))
//
// Or more simply, inspect the chain interactively:
//   openssl s_client -connect <your-ref>.supabase.co:443
//   (scroll to the last "BEGIN CERTIFICATE" block — that is the root)
//
// If your project's root CA differs from ISRG Root X1, replace the
// certificate string below with the correct PEM-encoded root CA.
//
// ----------------------------------------------------------------
// ALTERNATIVE: Amazon Root CA 1
// ----------------------------------------------------------------
// If your Supabase project is served via AWS CloudFront and the
// chain ends at Amazon Root CA 1, replace the string below with
// the Amazon Root CA 1 PEM (downloadable from
// https://www.amazontrust.com/repository/AmazonRootCA1.pem).
//
// ================================================================

// Raw string literal — no need to escape newlines.
// PROGMEM is intentionally NOT used: setCACert() requires a RAM
// pointer, and the cert (~1.5 KB) is a negligible heap allocation.
static const char SUPABASE_ROOT_CA[] =
    "-----BEGIN CERTIFICATE-----\n"
    "MIICCTCCAY6gAwIBAgINAgPlwGjvYxqccpBQUjAKBggqhkjOPQQDAzBHMQswCQYD\n"
    "VQQGEwJVUzEiMCAGA1UEChMZR29vZ2xlIFRydXN0IFNlcnZpY2VzIExMQzEUMBIG\n"
    "A1UEAxMLR1RTIFJvb3QgUjQwHhcNMTYwNjIyMDAwMDAwWhcNMzYwNjIyMDAwMDAw\n"
    "WjBHMQswCQYDVQQGEwJVUzEiMCAGA1UEChMZR29vZ2xlIFRydXN0IFNlcnZpY2Vz\n"
    "IExMQzEUMBIGA1UEAxMLR1RTIFJvb3QgUjQwdjAQBgcqhkjOPQIBBgUrgQQAIgNi\n"
    "AATzdHOnaItgrkO4NcWBMHtLSZ37wWHO5t5GvWvVYRg1rkDdc/eJkTBa6zzuhXyi\n"
    "QHY7qca4R9gq55KRanPpsXI5nymfopjTX15YhmUPoYRlBtHci8nHc8iMai/lxKvR\n"
    "HYqjQjBAMA4GA1UdDwEB/wQEAwIBhjAPBgNVHRMBAf8EBTADAQH/MB0GA1UdDgQW\n"
    "BBSATNbrdP9JNqPV2Py1PsVq8JQdjDAKBggqhkjOPQQDAwNpADBmAjEA6ED/g94D\n"
    "9J+uHXqnLrmvT/aDHQ4thQEd0dlq7A/Cr8deVl5c1RxYIigL9zC2L7F8AjEA8GE8\n"
    "p/SgguMh1YQdc4acLa/KNJvxn7kjNuK8YAOdgLOaVsjh4rsUecrNIdSUtUlD\n"
    "-----END CERTIFICATE-----\n";

