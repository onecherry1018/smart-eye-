package com.smarteys.assistant.utils

import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class AnalysisGateTest {
    @Test
    fun rejectsConcurrentAnalysisUntilReleased() {
        val gate = AnalysisGate(1_500)

        assertTrue(gate.tryAcquire(10_000))
        assertFalse(gate.tryAcquire(12_000))
        gate.release()
        assertTrue(gate.tryAcquire(12_000))
    }

    @Test
    fun rejectsFramesInsideMinimumInterval() {
        val gate = AnalysisGate(1_500)

        assertTrue(gate.tryAcquire(10_000))
        gate.release()
        assertFalse(gate.tryAcquire(11_499))
        assertTrue(gate.tryAcquire(11_500))
    }
}
