package com.smarteys.assistant.utils

import org.junit.Assert.assertEquals
import org.junit.Test

class LetterboxTransformTest {
    @Test
    fun landscapeImageIsVerticallyPadded() {
        val transform = LetterboxTransform.calculate(1280, 720, 640, 640)
        assertEquals(0.5f, transform.scale, 0.0001f)
        assertEquals(640, transform.resizedWidth)
        assertEquals(360, transform.resizedHeight)
        assertEquals(140f, transform.padY, 0.0001f)
        assertEquals(0f, transform.padX, 0.0001f)
    }

    @Test
    fun reversesModelCoordinates() {
        val transform = LetterboxTransform.calculate(1280, 720, 640, 640)
        assertEquals(640f, transform.sourceX(320f), 0.0001f)
        assertEquals(360f, transform.sourceY(320f), 0.0001f)
    }
}
