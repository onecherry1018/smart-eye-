package com.smarteys.assistant.utils

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class CurrencyFramingTest {
    @Test fun portraitFrameProducesCentralLandscapeCrop() {
        val crop = CurrencyFraming.centralBanknoteCrop(1080, 1920, 1f)
        assertTrue(crop.width > crop.height)
        assertEquals((1080 - crop.width) / 2, crop.left)
        assertEquals((1920 - crop.height) / 2, crop.top)
        assertTrue(crop.left >= 0 && crop.top >= 0)
    }

    @Test fun cropAlwaysStaysInsideSmallLandscapeFrame() {
        val crop = CurrencyFraming.centralBanknoteCrop(640, 360, 1.25f)
        assertTrue(crop.left + crop.width <= 640)
        assertTrue(crop.top + crop.height <= 360)
    }
}
