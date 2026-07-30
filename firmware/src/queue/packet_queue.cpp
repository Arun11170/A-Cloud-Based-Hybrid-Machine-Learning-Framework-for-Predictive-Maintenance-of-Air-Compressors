/**
 * @file    queue/packet_queue.cpp
 * @brief   LittleFS-Backed Circular Offline Telemetry Queue — Implementation
 */

#include "packet_queue.h"

// Maximum JSON payload size we will read back from flash (bytes).
// Sized to hold the 5-field telemetry packet with some headroom.
static constexpr size_t MAX_PAYLOAD_BYTES = 512;

// ---------------------------------------------------------------------------
// Construction
// ---------------------------------------------------------------------------

PacketQueue::PacketQueue()
    : _meta{QUEUE_META_MAGIC, 0, 0, 0},
      _mounted(false)
{}

// ---------------------------------------------------------------------------
// begin()
// ---------------------------------------------------------------------------

bool PacketQueue::begin() {
    // 'true' = format LittleFS partition if mount fails.
    // After a format the filesystem is empty, which is a safe starting state.
    if (!LittleFS.begin(true)) {
        Serial.println("[Queue] ERROR: LittleFS mount failed even after format attempt.");
        _mounted = false;
        return false;
    }

    // Create the queue directory on first use
    if (!LittleFS.exists(QUEUE_DIR)) {
        if (!LittleFS.mkdir(QUEUE_DIR)) {
            Serial.printf("[Queue] ERROR: Could not create directory %s.\n", QUEUE_DIR);
        }
    }

    // Restore queue state from the metadata file
    if (!_loadMeta()) {
        Serial.println("[Queue] No valid metadata found. Initialising empty queue.");
        _initMeta();
    }

    _mounted = true;

    // Report available flash space alongside queue depth
    size_t totalBytes = LittleFS.totalBytes();
    size_t usedBytes  = LittleFS.usedBytes();
    Serial.printf("[Queue] Ready. %u packet(s) queued. "
                  "Flash: %u / %u bytes used.\n",
                  _meta.count, usedBytes, totalBytes);
    return true;
}

// ---------------------------------------------------------------------------
// enqueue()
// ---------------------------------------------------------------------------

bool PacketQueue::enqueue(const char *jsonPayload) {
    if (!_mounted) {
        Serial.println("[Queue] WARN: Not mounted — packet dropped.");
        return false;
    }

    if (_meta.count >= MAX_QUEUE_SIZE) {
        Serial.printf("[Queue] WARN: Queue full (%u / %u). Packet dropped.\n",
                      _meta.count, MAX_QUEUE_SIZE);
        return false;
    }

    char path[48];
    _filePath(path, sizeof(path), _meta.tail);

    // FILE_WRITE ("w") creates the file if it does not exist and truncates it.
    File f = LittleFS.open(path, FILE_WRITE);
    if (!f) {
        Serial.printf("[Queue] ERROR: Cannot open %s for writing.\n", path);
        return false;
    }

    size_t written = f.print(jsonPayload);
    f.close();

    if (written == 0) {
        Serial.printf("[Queue] ERROR: Zero bytes written to %s.\n", path);
        LittleFS.remove(path);   // Clean up the empty file
        return false;
    }

    _meta.tail++;
    _meta.count++;
    _saveMeta();

    Serial.printf("[Queue] Enqueued. Size: %u / %u\n", _meta.count, MAX_QUEUE_SIZE);
    return true;
}

// ---------------------------------------------------------------------------
// flush()
// ---------------------------------------------------------------------------

void PacketQueue::flush(std::function<bool(const char *)> uploadFn) {
    if (!_mounted || isEmpty()) return;

    Serial.printf("[Queue] Flushing %u packet(s)...\n", _meta.count);

    uint32_t flushed = 0;
    char path[48];
    char buf[MAX_PAYLOAD_BYTES];

    while (!isEmpty()) {
        _filePath(path, sizeof(path), _meta.head);

        File f = LittleFS.open(path, FILE_READ);
        if (!f) {
            // File missing (e.g. corrupted mid-write on power loss) — advance and continue.
            Serial.printf("[Queue] WARN: Missing packet file %s. Skipping slot.\n", path);
            _meta.head++;
            _meta.count--;
            _saveMeta();
            continue;
        }

        size_t len = f.readBytes(buf, MAX_PAYLOAD_BYTES - 1);
        f.close();
        buf[len] = '\0';

        bool delivered = uploadFn(buf);

        if (!delivered) {
            // Transient failure — leave the packet in place, stop flushing.
            // The next flush() call will retry from this same packet.
            Serial.printf("[Queue] Flush paused at packet %u (transient error). "
                          "%u remaining.\n", _meta.head, _meta.count);
            break;
        }

        // Packet delivered — remove from flash and advance head.
        LittleFS.remove(path);
        _meta.head++;
        _meta.count--;
        _saveMeta();
        flushed++;
        esp_task_wdt_reset();   // Feed watchdog — flush of 500 packets can exceed 30 s

        // Brief inter-packet delay: avoids rate-limit bursts on Supabase
        // and yields CPU to the WiFi driver between uploads.
        delay(100);
    }

    if (flushed > 0) {
        Serial.printf("[Queue] Flush complete. Delivered: %u. Remaining: %u.\n",
                      flushed, _meta.count);
    }
}

// ---------------------------------------------------------------------------
// clear()
// ---------------------------------------------------------------------------

void PacketQueue::clear() {
    if (!_mounted) return;

    char path[48];
    uint32_t removed = 0;
    // Iterate by count rather than tail-head difference to guard against
    // corrupted metadata where tail < head or count > MAX_QUEUE_SIZE.
    uint32_t toDelete = (_meta.count < (uint32_t)MAX_QUEUE_SIZE)
                        ? _meta.count : (uint32_t)MAX_QUEUE_SIZE;
    for (uint32_t i = 0; i < toDelete; ++i) {
        uint32_t absIdx = _meta.head + i;
        _filePath(path, sizeof(path), absIdx);
        if (LittleFS.exists(path)) {
            LittleFS.remove(path);
            removed++;
        }
    }
    _initMeta();
    Serial.printf("[Queue] Cleared %u packet file(s).\n", removed);
}

// ---------------------------------------------------------------------------
// Private helpers
// ---------------------------------------------------------------------------

void PacketQueue::_filePath(char *buf, size_t bufLen, uint32_t absIdx) const {
    // Slot = absIdx modulo capacity — wraps cleanly through the ring.
    uint32_t slot = absIdx % static_cast<uint32_t>(MAX_QUEUE_SIZE);
    snprintf(buf, bufLen, "%s/pkt%05u.json", QUEUE_DIR, slot);
}

bool PacketQueue::_loadMeta() {
    File f = LittleFS.open(QUEUE_META_FILE, FILE_READ);
    if (!f) return false;

    if (f.size() != sizeof(QueueMeta)) {
        f.close();
        return false;
    }

    f.readBytes(reinterpret_cast<char *>(&_meta), sizeof(QueueMeta));
    f.close();

    if (_meta.magic != QUEUE_META_MAGIC) {
        Serial.printf("[Queue] WARN: Metadata magic 0x%08X != expected 0x%08X. Resetting.\n",
                      _meta.magic, QUEUE_META_MAGIC);
        return false;
    }

    // Sanity: count must not exceed capacity
    if (_meta.count > MAX_QUEUE_SIZE) {
        Serial.printf("[Queue] WARN: Metadata count %u > MAX_QUEUE_SIZE %u. Resetting.\n",
                      _meta.count, MAX_QUEUE_SIZE);
        return false;
    }

    // Sanity: tail - head must equal count; detects partially-written metadata.
    if (_meta.tail - _meta.head != _meta.count) {
        Serial.printf("[Queue] WARN: Metadata head/tail/count inconsistent "
                      "(head=%u tail=%u count=%u). Resetting.\n",
                      _meta.head, _meta.tail, _meta.count);
        return false;
    }

    return true;
}

bool PacketQueue::_saveMeta() {
    File f = LittleFS.open(QUEUE_META_FILE, FILE_WRITE);
    if (!f) {
        Serial.println("[Queue] ERROR: Cannot write queue metadata.");
        return false;
    }
    f.write(reinterpret_cast<const uint8_t *>(&_meta), sizeof(QueueMeta));
    f.close();
    return true;
}

bool PacketQueue::_initMeta() {
    _meta = {QUEUE_META_MAGIC, 0, 0, 0};
    return _saveMeta();
}
