package com.smarteys.assistant.inference

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtSession
import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import com.smarteys.assistant.utils.ModelAssets
import com.smarteys.assistant.utils.LetterboxTransform
import kotlinx.coroutines.*
import java.nio.FloatBuffer

/**
 * 物体检测器 —— 根据设备档位自动选择模型。
 * 输出：检测框列表 (label, confidence, [x1,y1,x2,y2])
 */
class ObjectDetector(private val context: Context) {
    data class Detection(
        val label: String,
        val confidence: Float,
        val x1: Float, val y1: Float,
        val x2: Float, val y2: Float
    )

    private var engine: InferenceEngine? = null
    private val labels = mutableListOf<String>()

    /** YOLOv8n 输入尺寸与阈值 */
    private val inputWidth = 640
    private val inputHeight = 640
    private val confThreshold = 0.55f
    private val nmsThreshold = 0.50f

    private var isLoaded = false

    /** 加载模型与标签 */
    suspend fun load(): Result<Unit> = withContext(Dispatchers.IO) {
        runCatching {
            ModelAssets.prepare(context)

            val modelPath = ModelAssets.getModelPath(context, "object_yolov8n.onnx")
            val labelPath = ModelAssets.getLabelPath(context, "coco_labels.txt")

            engine = InferenceEngine.create(context, InferenceEngine.Config(
                modelPath = modelPath,
                useNPU = false,
                useGPU = true
            ))

            // 加载标签（idx:name 格式）
            java.io.File(labelPath).bufferedReader().use { reader ->
                reader.forEachLine { line ->
                    if (line.isNotBlank()) {
                        val parts = line.split(":", limit = 2)
                        if (parts.size == 2) {
                            labels.add(parts[1].trim())
                        }
                    }
                }
            }

            isLoaded = true
        }
    }

    /**
     * 检测一帧图像中的物体。
     * @param bitmap CameraX ImageProxy 转换来的 Bitmap（RGB格式）
     * @return 检测结果列表，按置信度降序排列
     */
    suspend fun detect(bitmap: Bitmap): List<Detection> = withContext(Dispatchers.IO) {
        if (!isLoaded) return@withContext emptyList()

        val (inputTensor, transform) = preprocess(bitmap, inputWidth, inputHeight)
        try {
            engine?.let { eng ->
                val result = eng.run(mapOf("images" to inputTensor))
                val detections = result.getOrNull()?.let { res ->
                    postprocess(res, transform)
                } ?: emptyList()
                result.getOrNull()?.close()
                return@withContext detections
            }
            emptyList()
        } finally {
            inputTensor.close()
        }
    }

    private fun preprocess(bitmap: Bitmap, targetW: Int, targetH: Int): Pair<OnnxTensor, LetterboxTransform> {
        val transform = LetterboxTransform.calculate(bitmap.width, bitmap.height, targetW, targetH)
        val resized = Bitmap.createScaledBitmap(bitmap, transform.resizedWidth, transform.resizedHeight, true)
        val scaled = Bitmap.createBitmap(targetW, targetH, Bitmap.Config.ARGB_8888)
        Canvas(scaled).apply {
            drawColor(Color.rgb(114, 114, 114))
            drawBitmap(resized, transform.padX, transform.padY, null)
        }
        resized.recycle()

        val pixels = IntArray(targetW * targetH)
        scaled.getPixels(pixels, 0, targetW, 0, 0, targetW, targetH)

        val chwData = FloatArray(3 * targetW * targetH)
        val planeSize = targetW * targetH

        for (i in pixels.indices) {
            val pixel = pixels[i]
            val r = ((pixel shr 16) and 0xFF) / 255f
            val g = ((pixel shr 8) and 0xFF) / 255f
            val b = (pixel and 0xFF) / 255f

            chwData[i] = r
            chwData[planeSize + i] = g
            chwData[2 * planeSize + i] = b
        }

        scaled.recycle()
        return OnnxTensor.createTensor(InferenceEngine.getEnv(), java.nio.FloatBuffer.wrap(chwData),
            longArrayOf(1, 3, targetH.toLong(), targetW.toLong())) to transform
    }

    private fun postprocess(
        result: OrtSession.Result,
        transform: LetterboxTransform
    ): List<Detection> {
        /* Ultralytics YOLOv8 ONNX 输出格式: [1, 84, N]
         *   84 = 4 个 bbox 值 (cx, cy, w, h) + 80 个 COCO 类别置信度。
         * FloatBuffer 按 channel-first 连续存储，因此第 k 个通道、第 c 个候选框的
         * 下标是 k * N + c，不能按 c * 84 读取；后者会把坐标和类别错位，导致大量误报。
         */
        val detections = mutableListOf<Detection>()

        try {
            val outputTensor = result.get(0) as? OnnxTensor ?: return detections
            val shape = outputTensor.info.shape
            if (shape.size != 3 || shape[0] != 1L) return detections

            val channelFirst = shape[1] <= shape[2]
            val channels = if (channelFirst) shape[1].toInt() else shape[2].toInt()
            val numCells = if (channelFirst) shape[2].toInt() else shape[1].toInt()
            val numClasses = channels - 4
            if (numClasses <= 0 || numCells <= 0) return detections

            val raw = outputTensor.floatBuffer
            if (raw.remaining().toLong() < numCells.toLong() * channels) return detections

            fun value(channel: Int, cell: Int): Float = if (channelFirst) {
                raw[channel * numCells + cell]
            } else {
                raw[cell * channels + channel]
            }

            // 对每个预测单元找出最高置信度类别
            for (c in 0 until numCells) {
                // 找最高分的类别
                var maxScore = 0f
                var maxClassId = -1
                for (k in 0 until numClasses) {
                    val rawScore = value(4 + k, c)
                    // Ultralytics 导出的 YOLOv8 默认已经输出概率；保留对 logits 模型的兼容。
                    val score = if (rawScore in 0f..1f) rawScore else sigmoid(rawScore)
                    if (score > maxScore) {
                        maxScore = score
                        maxClassId = k
                    }
                }

                if (maxScore < confThreshold || maxClassId >= labels.size) continue

                val cx = value(0, c)
                val cy = value(1, c)
                val w = value(2, c)
                val h = value(3, c)
                if (w <= 0f || h <= 0f) continue

                val halfW = w / 2f
                val halfH = h / 2f
                val x1 = transform.sourceX(cx - halfW)
                val y1 = transform.sourceY(cy - halfH)
                val x2 = transform.sourceX(cx + halfW)
                val y2 = transform.sourceY(cy + halfH)

                if (x2 <= x1 || y2 <= y1) continue

                detections.add(Detection(
                    label = labels[maxClassId],
                    confidence = maxScore,
                    x1 = x1, y1 = y1,
                    x2 = x2, y2 = y2
                ))
            }
        } catch (_: Exception) { }

        return nms(detections, nmsThreshold).sortedByDescending { it.confidence }
    }

    private fun sigmoid(x: Float): Float {
        return (1.0 / (1.0 + kotlin.math.exp((-x).toDouble()))).toFloat()
    }

    private fun nms(detections: List<Detection>, iouThreshold: Float): List<Detection> {
        if (detections.size <= 1) return detections

        val sorted = detections.sortedByDescending { it.confidence }
        val keep = mutableListOf<Detection>()
        val suppressed = BooleanArray(sorted.size)

        for (i in sorted.indices) {
            if (suppressed[i]) continue
            keep.add(sorted[i])
            for (j in i + 1 until sorted.size) {
                if (suppressed[j]) continue
                if (sorted[i].label == sorted[j].label && iou(sorted[i], sorted[j]) > iouThreshold) {
                    suppressed[j] = true
                }
            }
        }
        return keep
    }

    private fun iou(a: Detection, b: Detection): Float {
        val xA = maxOf(a.x1, b.x1)
        val yA = maxOf(a.y1, b.y1)
        val xB = minOf(a.x2, b.x2)
        val yB = minOf(a.y2, b.y2)
        val inter = maxOf(0f, xB - xA) * maxOf(0f, yB - yA)
        val areaA = (a.x2 - a.x1) * (a.y2 - a.y1)
        val areaB = (b.x2 - b.x1) * (b.y2 - b.y1)
        return inter / (areaA + areaB - inter + 1e-6f)
    }

    fun release() {
        engine?.close()
        engine = null
        isLoaded = false
    }
}
