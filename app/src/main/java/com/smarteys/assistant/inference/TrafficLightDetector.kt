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

/**
 * 交通信号灯检测器。
 * 基于 traffic_light-2 YOLO-Nano 模型（3 类：红/绿/黄圆灯）。
 * 内置多帧一致性校验，避免闪烁/误检播报。
 */
class TrafficLightDetector(private val context: Context) {

    enum class LightState {
        RED, GREEN, YELLOW, UNKNOWN
    }

    data class TrafficLight(
        val state: LightState,
        val confidence: Float,
        val x: Float, val y: Float,
        val width: Float, val height: Float
    )

    private var engine: InferenceEngine? = null
    private var isLoaded = false
    private var inputName = "images"

    // YOLO-Nano 输入尺寸
    private val inputSize = 416
    private val confThreshold = 0.4f
    private val nmsThreshold = 0.5f

    /** 多帧一致性校验 */
    private val frameBuffer = mutableListOf<TrafficLight>()
    private val consistencyFrames = 2
    private var lastAnnounced: TrafficLight? = null
    private var missingFrames = 0

    suspend fun load(): Result<Unit> = withContext(Dispatchers.IO) {
        runCatching {
            ModelAssets.prepare(context)
            val modelPath = ModelAssets.getModelPath(context, "traffic_light_yolo_nano.onnx")
            engine = InferenceEngine.create(context, InferenceEngine.Config(
                modelPath = modelPath,
                useGPU = true,
                // 三星等设备的 NNAPI 驱动对该 YOLO 图支持不完整，创建 Session
                // 可能直接失败。CPU 执行在所有支持的 Android 版本上更稳定。
                useNPU = false
            ))
            engine?.getInputInfo()?.keys?.firstOrNull()?.let { inputName = it }
            isLoaded = true
        }
    }

    suspend fun detect(bitmap: Bitmap): TrafficLight? = withContext(Dispatchers.IO) {
        if (!isLoaded) return@withContext null

        val detections = runDetection(bitmap)
        if (detections.isEmpty()) {
            frameBuffer.clear()
            missingFrames++
            // Allow the same colour to be announced again after the camera has
            // genuinely left one signal and later finds another.
            if (missingFrames >= consistencyFrames) lastAnnounced = null
            return@withContext null
        }
        missingFrames = 0

        val best = detections.maxByOrNull { it.confidence } ?: return@withContext null

        // 多帧一致性校验
        frameBuffer.add(best)
        if (frameBuffer.size > consistencyFrames) frameBuffer.removeAt(0)
        if (frameBuffer.size < consistencyFrames) return@withContext null

        val consistent = frameBuffer.all { it.state == best.state }
        if (!consistent) return@withContext null

        if (lastAnnounced?.state == best.state) {
            return@withContext null
        }

        lastAnnounced = best
        return@withContext best
    }

    private fun runDetection(bitmap: Bitmap): List<TrafficLight> {
        val eng = engine ?: return emptyList()
        val results = mutableListOf<TrafficLight>()

        try {
            val transform = LetterboxTransform.calculate(bitmap.width, bitmap.height, inputSize, inputSize)
            val resized = Bitmap.createScaledBitmap(bitmap, transform.resizedWidth, transform.resizedHeight, true)
            val scaled = Bitmap.createBitmap(inputSize, inputSize, Bitmap.Config.ARGB_8888)
            Canvas(scaled).apply {
                drawColor(Color.rgb(114, 114, 114))
                drawBitmap(resized, transform.padX, transform.padY, null)
            }
            resized.recycle()
            val inputTensor = preprocess(scaled)
            scaled.recycle()

            inputTensor.use { tensor ->
                val res = eng.run(mapOf(inputName to tensor)).getOrNull() ?: return@use
                res.use resultUse@ {
                    // YOLO 输出: [1, 7, 3549]（channel-first，4 bbox + 3 class logits）
                    val outputName = eng.getOutputInfo().keys.firstOrNull() ?: return@resultUse
                    val output = it.get(outputName).orElse(null) as? OnnxTensor ?: return@resultUse
                    val detections = parseYoloOutput(output, transform)
                    results.addAll(applyNMS(detections))
                }
            }
        } catch (e: Exception) {
            e.printStackTrace()
        }

        return results
    }

    private fun preprocess(bitmap: Bitmap): OnnxTensor {
        val w = bitmap.width; val h = bitmap.height
        val pixels = IntArray(w * h)
        bitmap.getPixels(pixels, 0, w, 0, 0, w, h)

        val planeSize = w * h
        val data = FloatArray(3 * planeSize)

        for (i in pixels.indices) {
            val pixel = pixels[i]
            data[i] = ((pixel shr 16) and 0xFF) / 255f
            data[planeSize + i] = ((pixel shr 8) and 0xFF) / 255f
            data[2 * planeSize + i] = (pixel and 0xFF) / 255f
        }

        return OnnxTensor.createTensor(
            InferenceEngine.getEnv(), java.nio.FloatBuffer.wrap(data),
            longArrayOf(1L, 3L, h.toLong(), w.toLong())
        )
    }

    private fun parseYoloOutput(
        tensor: OnnxTensor, transform: LetterboxTransform
    ): List<TrafficLight> {
        val results = mutableListOf<TrafficLight>()
        val shape = tensor.info.shape
        val data = tensor.floatBuffer

        // traffic_light-2 输出格式: [1, 7, 3549]（channel-first）
        // 通道 0-3: cx, cy, w, h（416×416 letterbox 输入像素坐标）
        // 通道 4-6: 3 类分数（红/绿/黄），取 argmax 得类别
        if (shape.size == 3 && shape[1] == 7L) {
            val numBoxes = shape[2].toInt()
            val stride = numBoxes // 每个通道的偏移步长
            val boxes = mutableListOf<TrafficLight>()

            for (i in 0 until numBoxes) {
                val cx = data[i]
                val cy = data[stride + i]
                val bw = data[2 * stride + i]
                val bh = data[3 * stride + i]

                // 通道 4-6 取 argmax 得类别
                val redScore = data[4 * stride + i]
                val greenScore = data[5 * stride + i]
                val yellowScore = data[6 * stride + i]

                val (classId, logit) = when {
                    redScore >= greenScore && redScore >= yellowScore -> 0 to redScore
                    greenScore >= redScore && greenScore >= yellowScore -> 1 to greenScore
                    else -> 2 to yellowScore
                }

                if (logit < confThreshold) continue
                val state = lightStateForClassId(classId)

                val left = transform.sourceX(cx - bw / 2f)
                val top = transform.sourceY(cy - bh / 2f)
                val right = transform.sourceX(cx + bw / 2f)
                val bottom = transform.sourceY(cy + bh / 2f)
                if (right <= left || bottom <= top) continue
                boxes.add(TrafficLight(
                    state = state,
                    confidence = logit,
                    x = left,
                    y = top,
                    width = right - left,
                    height = bottom - top
                ))
            }

            results.addAll(applyNMS(boxes))
        }

        return results
    }

    /** IoU 计算 + NMS */
    private fun applyNMS(boxes: List<TrafficLight>): List<TrafficLight> {
        if (boxes.size <= 1) return boxes

        val sorted = boxes.sortedByDescending { it.confidence }.toMutableList()
        val kept = mutableListOf<TrafficLight>()

        while (sorted.isNotEmpty()) {
            val best = sorted.removeAt(0)
            kept.add(best)

            val iter = sorted.iterator()
            while (iter.hasNext()) {
                val other = iter.next()
                if (iou(best, other) > nmsThreshold) {
                    iter.remove()
                }
            }
        }

        return kept
    }

    private fun iou(a: TrafficLight, b: TrafficLight): Float {
        val interLeft = maxOf(a.x, b.x)
        val interTop = maxOf(a.y, b.y)
        val interRight = minOf(a.x + a.width, b.x + b.width)
        val interBottom = minOf(a.y + a.height, b.y + b.height)
        if (interRight <= interLeft || interBottom <= interTop) return 0f

        val interArea = (interRight - interLeft) * (interBottom - interTop)
        val areaA = a.width * a.height
        val areaB = b.width * b.height
        return interArea / (areaA + areaB - interArea).coerceAtLeast(1f)
    }

    fun toSpeechText(light: TrafficLight): String {
        return speechTextFor(light.state)
    }

    fun release() {
        engine?.close(); engine = null; isLoaded = false
    }

    companion object {
        /** Must match the exported model metadata: 0=red, 1=green, 2=yellow. */
        fun lightStateForClassId(classId: Int): LightState = when (classId) {
            0 -> LightState.RED
            1 -> LightState.GREEN
            2 -> LightState.YELLOW
            else -> LightState.UNKNOWN
        }

        fun speechTextFor(state: LightState): String = when (state) {
            LightState.RED -> "红灯，请勿通行"
            LightState.GREEN -> "检测到绿灯，请确认是行人信号并确认路口安全后通行"
            LightState.YELLOW -> "黄灯，请注意，暂勿通行"
            LightState.UNKNOWN -> "无法确定信号灯状态，请勿通行"
        }
    }
}
