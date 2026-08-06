package com.smarteys.assistant.utils

import java.util.concurrent.atomic.AtomicBoolean

/** 保证推理不重叠，并限制连续两次推理的最小间隔。 */
class AnalysisGate(private val minimumIntervalMs: Long) {
    private val busy = AtomicBoolean(false)
    @Volatile private var lastAcceptedAt = Long.MIN_VALUE

    fun tryAcquire(nowMs: Long): Boolean {
        if (!busy.compareAndSet(false, true)) return false
        val elapsed = if (lastAcceptedAt == Long.MIN_VALUE) Long.MAX_VALUE else nowMs - lastAcceptedAt
        if (elapsed < minimumIntervalMs) {
            busy.set(false)
            return false
        }
        lastAcceptedAt = nowMs
        return true
    }

    fun release() {
        busy.set(false)
    }
}
