package com.smarteys.assistant.utils

import org.junit.Assert.assertEquals
import org.junit.Test

class OcrImageSizingTest {
    @Test
    fun preservesLandscapeRatioWithoutSquareDistortion() {
        assertEquals(640 to 352, OcrImageSizing.detectorSize(1280, 720, 640))
    }

    @Test
    fun dimensionsAreMultiplesOf32() {
        val (width, height) = OcrImageSizing.detectorSize(403, 301, 640)
        assertEquals(0, width % 32)
        assertEquals(0, height % 32)
    }
}
