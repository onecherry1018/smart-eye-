package com.smarteys.assistant.scene

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class SceneModeSafetyTest {
    @Test fun generalModePrioritizesObjectDetection() {
        assertEquals(setOf(SceneMode.Module.OBJECT_DETECTION), SceneMode.GENERAL.activeModules)
        assertFalse(SceneMode.Module.OCR in SceneMode.GENERAL.activeModules)
    }

    @Test fun specializedModesRunOnlyTheirRequiredModel() {
        assertEquals(setOf(SceneMode.Module.TRAFFIC_LIGHT), SceneMode.CROSSING.activeModules)
        assertEquals(setOf(SceneMode.Module.OCR), SceneMode.READING.activeModules)
        assertEquals(setOf(SceneMode.Module.CURRENCY, SceneMode.Module.OCR), SceneMode.PAYMENT.activeModules)
        assertTrue(SceneMode.Module.OBJECT_DETECTION in SceneMode.FINDING.activeModules)
    }
}
