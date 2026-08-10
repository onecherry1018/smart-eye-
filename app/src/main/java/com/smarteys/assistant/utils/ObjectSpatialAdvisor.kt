package com.smarteys.assistant.utils

import com.smarteys.assistant.inference.ObjectDetector

/** Converts object boxes into coarse directions and conservative proximity warnings. */
object ObjectSpatialAdvisor {
    enum class Direction(val speech: String) {
        LEFT("左前方"), FRONT("前方"), RIGHT("右前方")
    }

    data class PositionedObject(
        val detection: ObjectDetector.Detection,
        val direction: Direction,
        val isTooClose: Boolean
    )

    fun position(
        detection: ObjectDetector.Detection,
        frameWidth: Int,
        frameHeight: Int
    ): PositionedObject {
        if (frameWidth <= 0 || frameHeight <= 0) {
            return PositionedObject(detection, Direction.FRONT, false)
        }

        val centerX = ((detection.x1 + detection.x2) / 2f) / frameWidth
        val direction = when {
            centerX < 0.38f -> Direction.LEFT
            centerX > 0.62f -> Direction.RIGHT
            else -> Direction.FRONT
        }

        val widthRatio = ((detection.x2 - detection.x1) / frameWidth).coerceAtLeast(0f)
        val heightRatio = ((detection.y2 - detection.y1) / frameHeight).coerceAtLeast(0f)
        val areaRatio = widthRatio * heightRatio
        val bottomRatio = detection.y2 / frameHeight
        // A monocular camera cannot measure metres. A large, low box is used as a
        // deliberately conservative indication that an obstacle fills the view.
        val isTooClose = detection.confidence >= 0.60f && bottomRatio >= 0.72f &&
            (areaRatio >= 0.20f || widthRatio >= 0.62f || heightRatio >= 0.72f)

        return PositionedObject(detection, direction, isTooClose)
    }
}
