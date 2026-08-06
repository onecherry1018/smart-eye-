package com.smarteys.assistant.utils

import com.smarteys.assistant.inference.ObjectDetector
import com.smarteys.assistant.inference.OCREngine
import com.smarteys.assistant.inference.TrafficLightDetector
import com.smarteys.assistant.inference.CurrencyRecognizer
import com.smarteys.assistant.scene.SceneAnalyzer

/**
 * 多源感知结果融合工具。
 * 处理冲突、冗余、优先级仲裁，输出最终的结构化感知结果。
 */
object ResultFusion {

    /**
     * 物体检测结果筛选：过滤低置信度、合并重叠框。
     */
    fun filterDetections(
        detections: List<ObjectDetector.Detection>,
        minConfidence: Float = 0.45f,
        iouThreshold: Float = 0.50f
    ): List<ObjectDetector.Detection> {
        val filtered = detections.filter { it.confidence >= minConfidence }
        return nonMaxSuppression(filtered, iouThreshold)
    }

    /**
     * 简化版 NMS（Non-Maximum Suppression）。
     */
    private fun nonMaxSuppression(
        detections: List<ObjectDetector.Detection>,
        iouThreshold: Float
    ): List<ObjectDetector.Detection> {
        val sorted = detections.sortedByDescending { it.confidence }
        val keep = mutableListOf<ObjectDetector.Detection>()

        for (det in sorted) {
            var shouldKeep = true
            for (kept in keep) {
                if (computeIoU(det, kept) > iouThreshold) {
                    shouldKeep = false
                    break
                }
            }
            if (shouldKeep) keep.add(det)
        }
        return keep
    }

    private fun computeIoU(a: ObjectDetector.Detection, b: ObjectDetector.Detection): Float {
        val x1 = maxOf(a.x1, b.x1)
        val y1 = maxOf(a.y1, b.y1)
        val x2 = minOf(a.x2, b.x2)
        val y2 = minOf(a.y2, b.y2)

        val interArea = maxOf(0f, x2 - x1) * maxOf(0f, y2 - y1)
        val areaA = (a.x2 - a.x1) * (a.y2 - a.y1)
        val areaB = (b.x2 - b.x1) * (b.y2 - b.y1)
        val union = areaA + areaB - interArea

        return if (union > 0f) interArea / union else 0f
    }

    /**
     * 基于检测框大小估算物体距离（单目近似）。
     * 假设已知物体真实尺寸的映射表，用焦距近似反推。
     */
    fun estimateDistance(boxWidth: Float, boxHeight: Float, knownWidthMeters: Float = 0.5f): Float {
        // 简化公式：距离 = (焦距 * 真实宽度) / 像素宽度
        // 此处使用经验焦距值，实际需标定
        val focalLengthPixels = 800f   // 经验值
        return (focalLengthPixels * knownWidthMeters) / boxWidth
    }

    /**
     * 文字块按阅读顺序合并。
     */
    fun mergeTextBlocks(blocks: List<OCREngine.TextBlock>): String {
        return blocks
            .sortedWith(compareBy({ it.boundingBox.top / 30 }, { it.boundingBox.left }))
            .joinToString("\n") { it.text }
    }

    /**
     * 优先级仲裁 —— 当多个高优信息同时出现时决定播报顺序。
     * 优先级：安全 > 障碍物 > 文字 > 其他
     */
    fun prioritizeForSpeech(result: SceneAnalyzer.SceneResult): List<String> {
        val priorities = mutableListOf<String>()

        // 优先级1：信号灯（安全最高）
        result.trafficLight?.let { priorities.add(it.state.name) }

        // 优先级2：近距离障碍物
        result.objects
            .filter { estimateDistance(it.x2 - it.x1, it.y2 - it.y1) < 2f }
            .forEach { priorities.add("${it.label}：很近") }

        // 优先级3：文字信息
        if (result.textBlocks.isNotEmpty()) {
            priorities.add(mergeTextBlocks(result.textBlocks))
        }

        // 优先级4：远距离物体
        result.objects
            .filter { estimateDistance(it.x2 - it.x1, it.y2 - it.y1) >= 2f }
            .take(3)
            .forEach { priorities.add(it.label) }

        return priorities
    }
}
