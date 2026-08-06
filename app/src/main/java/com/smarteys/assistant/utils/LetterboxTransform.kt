package com.smarteys.assistant.utils

import kotlin.math.min
import kotlin.math.roundToInt

/** YOLO letterbox 的缩放与坐标逆变换参数。 */
data class LetterboxTransform(
    val sourceWidth: Int,
    val sourceHeight: Int,
    val targetWidth: Int,
    val targetHeight: Int,
    val scale: Float,
    val resizedWidth: Int,
    val resizedHeight: Int,
    val padX: Float,
    val padY: Float
) {
    fun sourceX(modelX: Float): Float =
        ((modelX - padX) / scale).coerceIn(0f, sourceWidth.toFloat())

    fun sourceY(modelY: Float): Float =
        ((modelY - padY) / scale).coerceIn(0f, sourceHeight.toFloat())

    companion object {
        fun calculate(sourceWidth: Int, sourceHeight: Int, targetWidth: Int, targetHeight: Int): LetterboxTransform {
            require(sourceWidth > 0 && sourceHeight > 0 && targetWidth > 0 && targetHeight > 0)
            val scale = min(targetWidth / sourceWidth.toFloat(), targetHeight / sourceHeight.toFloat())
            val resizedWidth = (sourceWidth * scale).roundToInt().coerceAtMost(targetWidth)
            val resizedHeight = (sourceHeight * scale).roundToInt().coerceAtMost(targetHeight)
            return LetterboxTransform(
                sourceWidth, sourceHeight, targetWidth, targetHeight, scale,
                resizedWidth, resizedHeight,
                (targetWidth - resizedWidth) / 2f,
                (targetHeight - resizedHeight) / 2f
            )
        }
    }
}
