package com.smarteys.assistant.utils

import com.smarteys.assistant.inference.ObjectDetector
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class ObjectSpatialAdvisorTest {
    private fun detection(x1: Float, y1: Float, x2: Float, y2: Float) =
        ObjectDetector.Detection("chair", 0.9f, x1, y1, x2, y2)

    @Test fun mapsHorizontalPositionToSpeechDirection() {
        assertEquals(ObjectSpatialAdvisor.Direction.LEFT,
            ObjectSpatialAdvisor.position(detection(0f, 200f, 200f, 800f), 1000, 1000).direction)
        assertEquals(ObjectSpatialAdvisor.Direction.FRONT,
            ObjectSpatialAdvisor.position(detection(400f, 200f, 600f, 800f), 1000, 1000).direction)
        assertEquals(ObjectSpatialAdvisor.Direction.RIGHT,
            ObjectSpatialAdvisor.position(detection(800f, 200f, 1000f, 800f), 1000, 1000).direction)
    }

    @Test fun warnsOnlyForLargeLowBoxes() {
        assertTrue(ObjectSpatialAdvisor.position(detection(150f, 100f, 850f, 950f), 1000, 1000).isTooClose)
        assertFalse(ObjectSpatialAdvisor.position(detection(400f, 200f, 600f, 500f), 1000, 1000).isTooClose)
    }
}
