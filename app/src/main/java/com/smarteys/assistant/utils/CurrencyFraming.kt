package com.smarteys.assistant.utils

/** Calculates central landscape crops that resemble a banknote in a portrait camera frame. */
object CurrencyFraming {
    data class Crop(val left: Int, val top: Int, val width: Int, val height: Int)

    fun centralBanknoteCrop(frameWidth: Int, frameHeight: Int, heightScale: Float): Crop {
        require(frameWidth > 0 && frameHeight > 0)
        val width = (frameWidth * 0.96f).toInt().coerceIn(1, frameWidth)
        val desiredHeight = (width / 1.9f * heightScale).toInt()
        val height = desiredHeight.coerceIn(1, frameHeight)
        return Crop(
            left = (frameWidth - width) / 2,
            top = (frameHeight - height) / 2,
            width = width,
            height = height
        )
    }
}
