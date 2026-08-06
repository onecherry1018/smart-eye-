package com.smarteys.assistant.utils

import kotlin.math.roundToInt

object OcrImageSizing {
    /** 保持宽高比，将最长边限制到 limit，并将两边调整为 32 的倍数。 */
    fun detectorSize(width: Int, height: Int, limit: Int): Pair<Int, Int> {
        require(width > 0 && height > 0 && limit >= 32)
        val ratio = minOf(1f, limit / maxOf(width, height).toFloat())
        fun aligned(value: Int): Int = ((value * ratio / 32f).roundToInt() * 32).coerceAtLeast(32)
        return aligned(width).coerceAtMost(limit) to aligned(height).coerceAtMost(limit)
    }
}
