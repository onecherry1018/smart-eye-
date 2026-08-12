package com.smarteys.assistant.inference

import org.junit.Assert.assertEquals
import org.junit.Assert.assertThrows
import org.junit.Test

class CurrencyLabelsTest {
    @Test
    fun parsesImageFolderClassOrder() {
        val labels = CurrencyLabels.parse(
            sequenceOf("100元", "10元", "1元", "20元", "50元", "5元")
        )

        assertEquals("100元", labels[0])
        assertEquals("1元", labels[2])
        assertEquals("5元", labels[5])
    }

    @Test
    fun rejectsIncompleteLabels() {
        assertThrows(IllegalArgumentException::class.java) {
            CurrencyLabels.parse(sequenceOf("1元", "5元"))
        }
    }

    @Test
    fun acceptsNonCurrencyClass() {
        val labels = CurrencyLabels.parse(
            sequenceOf("100元", "10元", "1元", "20元", "50元", "5元", "非纸币")
        )
        assertEquals("非纸币", labels.last())
    }
}
