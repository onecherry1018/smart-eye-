package com.smarteys.assistant.utils

import com.smarteys.assistant.inference.CurrencyRecognizer
import com.smarteys.assistant.inference.OCREngine

/** Combines denomination text with the visual classifier without guessing on conflicts. */
object CurrencyOcrFusion {
    private val denominations = listOf(100, 50, 20, 10, 5, 1)

    data class OcrEvidence(val value: Int, val confidence: Float)

    data class TextEvidence(
        val text: String,
        val confidence: Float,
        val area: Int = 1
    )

    fun extract(blocks: List<OCREngine.TextBlock>): OcrEvidence? {
        return extractText(blocks.map { block ->
            TextEvidence(
                block.text,
                block.confidence,
                block.boundingBox.width().coerceAtLeast(1) * block.boundingBox.height().coerceAtLeast(1)
            )
        })
    }

    fun extractText(blocks: List<TextEvidence>): OcrEvidence? {
        val evidence = blocks.mapNotNull { block ->
            if (block.confidence < 0.55f) return@mapNotNull null
            val normalized = block.text
                .replace('Ｏ', '0').replace('O', '0').replace('o', '0')
                .replace('Ｉ', '1').replace('I', '1').replace('l', '1')
                .replace(" ", "")
            val value = denominations.firstOrNull { denomination ->
                Regex("(?<![0-9])$denomination(?![0-9])").containsMatchIn(normalized)
            } ?: return@mapNotNull null
            Triple(value, block.confidence, block.area)
        }
        if (evidence.isEmpty()) return null

        val grouped = evidence.groupBy { it.first }
        val ranked = grouped.map { (value, items) ->
            val score = items.maxOf { it.second } + if (items.size >= 2) 0.12f else 0f
            Triple(value, score.coerceAtMost(1f), items.maxOf { it.third })
        }.sortedWith(compareByDescending<Triple<Int, Float, Int>> { it.second }.thenByDescending { it.third })
        if (ranked.size > 1 && ranked[0].second - ranked[1].second < 0.10f) return null
        return OcrEvidence(ranked[0].first, ranked[0].second)
    }

    fun fuse(
        classifier: CurrencyRecognizer.CurrencyResult?,
        ocr: OcrEvidence?
    ): CurrencyRecognizer.CurrencyResult? {
        if (classifier != null && ocr != null) {
            if (classifier.value.toInt() != ocr.value) return null
            return classifier.copy(confidence = maxOf(classifier.confidence, ocr.confidence))
        }
        // A very clear denomination seen twice by OCR may stand alone. The bonus in
        // extract() means a single accidental number cannot pass this threshold.
        if (ocr != null && ocr.confidence >= 0.90f) {
            return CurrencyRecognizer.CurrencyResult(
                CurrencyRecognizer.CurrencyType.CNY,
                "${ocr.value}元",
                ocr.value.toFloat(),
                ocr.confidence
            )
        }
        return classifier?.takeIf { it.confidence >= 0.62f }
    }
}
