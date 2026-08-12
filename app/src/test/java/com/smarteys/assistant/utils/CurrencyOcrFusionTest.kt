package com.smarteys.assistant.utils

import com.smarteys.assistant.inference.CurrencyRecognizer
import org.junit.Assert.*
import org.junit.Test

class CurrencyOcrFusionTest {
    private fun block(text: String, confidence: Float = 0.9f) =
        CurrencyOcrFusion.TextEvidence(text, confidence, 16_000)

    private fun model(value: Int, confidence: Float = 0.7f) = CurrencyRecognizer.CurrencyResult(
        CurrencyRecognizer.CurrencyType.CNY, "${value}元", value.toFloat(), confidence
    )

    @Test fun extractsSupportedDenomination() {
        assertEquals(20, CurrencyOcrFusion.extractText(listOf(block("20 元")))?.value)
    }

    @Test fun doesNotReadPartOfSerialNumber() {
        assertNull(CurrencyOcrFusion.extractText(listOf(block("20260812"))))
    }

    @Test fun matchingModelAndOcrAreAccepted() {
        assertEquals(50f, CurrencyOcrFusion.fuse(model(50), CurrencyOcrFusion.OcrEvidence(50, 0.8f))?.value)
    }

    @Test fun conflictIsRejected() {
        assertNull(CurrencyOcrFusion.fuse(model(10), CurrencyOcrFusion.OcrEvidence(100, 0.95f)))
    }

    @Test fun weakModelWithoutOcrIsRejected() {
        assertNull(CurrencyOcrFusion.fuse(model(10, 0.5f), null))
    }
}
