#pragma once

/**
 * @file    queue/packet_queue.h
 * @brief   LittleFS-Backed Circular Offline Telemetry Queue
 *
 * Stores JSON telemetry payloads on the ESP32's internal flash filesystem
 * (LittleFS) when WiFi or Supabase is temporarily unavailable.
 * Survives reboots and power loss.
 *
 * -----------------------------------------------------------------------
 * Design
 * -----------------------------------------------------------------------
 *
 * FIFO ordering:  Flush always delivers packets in the order they were
 *                 enqueued.  InferenceService depends on chronological
 *                 row order for correct window construction.
 *
 * Slot addressing:
 *   Each packet occupies a numbered slot file  /queue/pktNNNNN.json
 *   where NNNNN = absolute_index % MAX_QUEUE_SIZE.
 *   Two monotonically increasing counters (head, tail) track the oldest
 *   and next-write positions.  `count` disambiguates empty vs. full:
 *     isEmpty()  ↔  count == 0
 *     isFull()   ↔  count == MAX_QUEUE_SIZE
 *
 * Overflow policy:  When full, new packets are DROPPED (not oldest-evicted).
 *   The InferenceService likely already has the oldest packets in its in-memory
 *   buffer, so keeping them in flash serves no additional purpose.
 *
 * Persistence:  Queue metadata (head, tail, count, magic sentinel) is written
 *   to /qmeta.bin after every enqueue and dequeue.  On power-loss recovery,
 *   begin() re-reads this file and resumes from the correct position.
 *
 * Capacity:  500 packets × ~200 bytes each ≈ 100 KB — well within the
 *   ~1.5 MB LittleFS partition on the min_spiffs partition scheme.
 *
 * Flush behaviour:  flush() stops on the first transient upload failure so
 *   FIFO order is preserved.  Permanently-failed packets are dropped and
 *   the flush continues (caller returns true for these).
 *
 * -----------------------------------------------------------------------
 * Paths (from config.h)
 * -----------------------------------------------------------------------
 *   QUEUE_DIR       /queue
 *   QUEUE_META_FILE /qmeta.bin
 *   QUEUE_META_MAGIC 0xACC01A01
 */

#include <Arduino.h>
#include <LittleFS.h>
#include <functional>
#include <esp_task_wdt.h>   // PATCH 10: watchdog feed inside flush() for large queue drains
#include "../../config.h"

class PacketQueue {
public:
    PacketQueue();

    /**
     * Mount LittleFS and restore queue state from flash.
     * Formats LittleFS on mount failure (safe — queue would be empty anyway).
     *
     * @return true  if LittleFS is mounted and queue is ready.
     * @return false on persistent mount failure (rare hardware fault).
     */
    bool begin();

    /**
     * Append a payload to the queue tail.
     *
     * @param jsonPayload  Null-terminated JSON string (≤ 511 bytes recommended).
     * @return true  if the packet was stored successfully.
     * @return false if the queue is full or an I/O error occurred.
     */
    bool enqueue(const char *jsonPayload);

    /**
     * Flush all queued packets through the provided upload function.
     *
     * For each packet (oldest first):
     *   - Calls uploadFn(payload).
     *   - true return  → packet delivered; delete from flash, advance head.
     *   - false return → transient failure; stop flush, leave packet in place.
     *
     * A 100 ms inter-packet delay avoids flooding the Supabase rate limiter.
     *
     * @param uploadFn  Callable bool(const char*).  true = delivered.
     */
    void flush(std::function<bool(const char *)> uploadFn);

    /** @return Number of packets currently in the queue. */
    int  size()    const { return static_cast<int>(_meta.count); }

    /** @return true if no packets are queued. */
    bool isEmpty() const { return _meta.count == 0; }

    /**
     * Delete all queued packet files and reset metadata to empty.
     * Intended for diagnostics / factory-reset only — not called automatically.
     */
    void clear();

private:
    // Persisted queue state (written to QUEUE_META_FILE after every mutation)
    struct QueueMeta {
        uint32_t magic;   ///< QUEUE_META_MAGIC — validates the file
        uint32_t head;    ///< Absolute index of the oldest (next-to-read) packet
        uint32_t tail;    ///< Absolute index of the next write slot
        uint32_t count;   ///< Current number of queued packets
    };

    QueueMeta _meta;
    bool      _mounted;

    /** Build the LittleFS path for an absolute packet index. */
    void _filePath(char *buf, size_t bufLen, uint32_t absIdx) const;

    bool _loadMeta();   ///< Read QueueMeta from flash; returns false if invalid.
    bool _saveMeta();   ///< Write QueueMeta to flash.
    bool _initMeta();   ///< Reset to empty and persist.
};
