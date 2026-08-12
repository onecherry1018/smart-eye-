package com.smarteys.assistant.inference

import ai.onnxruntime.OnnxTensor
import android.content.Context
import android.graphics.Bitmap
import com.smarteys.assistant.utils.ModelAssets
import com.smarteys.assistant.utils.CurrencyFraming
import kotlinx.coroutines.*
import kotlin.math.exp
import java.io.File

/**
 * 货币面额识别器。
 * MobileNet V4 多视图分类与连续帧确认。
 * 支持人民币（可扩展美元/欧元等）。
 */
class CurrencyRecognizer(private val context: Context) {

    enum class CurrencyType { CNY, USD, EUR, JPY }

    data class CurrencyResult(
        val type: CurrencyType,
        val denomination: String,
        val value: Float,
        val confidence: Float,
        val isOldVersion: Boolean = false
    )

    // 由训练脚本按 ImageFolder 的索引顺序导出，禁止在客户端手写顺序。
    private var cnyLabels: List<String> = emptyList()
    private val cnyValues = mapOf(
        "1元" to 1f, "5元" to 5f, "10元" to 10f,
        "20元" to 20f, "50元" to 50f, "100元" to 100f
    )

    private var clsEngine: InferenceEngine? = null
    private var isLoaded = false
    private var inputName = "input"

    // MobileNet V4 输入尺寸
    private val inputSize = 224

    suspend fun load(): Result<Unit> = withContext(Dispatchers.IO) {
        runCatching {
            ModelAssets.prepare(context)
            cnyLabels = File(
                ModelAssets.getLabelPath(context, "currency_labels.txt")
            ).useLines { lines -> CurrencyLabels.parse(lines) }

            clsEngine = InferenceEngine.create(context, InferenceEngine.Config(
                modelPath = ModelAssets.getModelPath(context, "currency_mobilenet_v4.onnx"),
                useGPU = false
            ))
            clsEngine?.getInputInfo()?.keys?.firstOrNull()?.let { inputName = it }

            isLoaded = true
        }
    }

    suspend fun recognize(bitmap: Bitmap): CurrencyResult? = withContext(Dispatchers.IO) {
        if (!isLoaded) return@withContext null

        return@withContext runClassification(bitmap)
    }

    private fun runClassification(bitmap: Bitmap): CurrencyResult? {
        val eng = clsEngine ?: return null

        try {
            // A phone frame is usually portrait while a banknote is landscape.
            // Crop three central horizontal bands instead of squashing the full frame.
            val views = listOf(0.82f, 1.0f, 1.22f).map { scale -> banknoteCrop(bitmap, scale) }
            val scoreSets = mutableListOf<FloatArray>()
            try {
                for (view in views) {
                    val scaled = Bitmap.createScaledBitmap(view, inputSize, inputSize, true)
                    val inputTensor = preprocess(scaled)
                    scaled.recycle()
                    inputTensor.use { tensor ->
                        val res = eng.run(mapOf(inputName to tensor)).getOrNull() ?: return null
                        res.use {
                            val outputName = eng.getOutputInfo().keys.firstOrNull() ?: return null
                            val output = it.get(outputName).orElse(null) as? OnnxTensor ?: return null
                            val scores = softmaxScores(output) ?: return null
                            scoreSets.add(scores)
                        }
                    }
                }
            } finally {
                views.filter { it !== bitmap }.forEach { it.recycle() }
            }

            val winners = scoreSets.map { scores -> scores.indices.maxBy { scores[it] } }
            val bestIndex = winners.groupingBy { it }.eachCount().maxByOrNull { it.value }?.key ?: return null
            // Two of three framing scales must independently agree. This is fast
            // enough for a glance but rejects a single unstable crop.
            if (winners.count { it == bestIndex } < 2) return null
            val agreeingScores = scoreSets.filter { scores -> scores.indices.maxBy { scores[it] } == bestIndex }
            val bestScore = agreeingScores.map { it[bestIndex] }.average().toFloat()
            val averageScores = FloatArray(cnyLabels.size) { index ->
                agreeingScores.map { it[index] }.average().toFloat()
            }
            val secondScore = averageScores.indices.filter { it != bestIndex }
                .maxOfOrNull { averageScores[it] } ?: 0f
            if (bestScore < 0.42f || bestScore - secondScore < 0.06f) return null
            val label = cnyLabels[bestIndex]
            if (label == CurrencyLabels.NON_CURRENCY_LABEL) return null
            return CurrencyResult(CurrencyType.CNY, label, cnyValues[label] ?: 0f, bestScore)
        } catch (e: Exception) {
            e.printStackTrace()
        }
        return null
    }

    private fun preprocess(bitmap: Bitmap): OnnxTensor {
        val w = bitmap.width; val h = bitmap.height
        val pixels = IntArray(w * h)
        bitmap.getPixels(pixels, 0, w, 0, 0, w, h)

        val planeSize = w * h
        val data = FloatArray(3 * planeSize)

        // MobileNet 标准预处理: RGB, mean=0.485/0.456/0.406, std=0.229/0.224/0.225
        val mean = floatArrayOf(0.485f, 0.456f, 0.406f)
        val std = floatArrayOf(0.229f, 0.224f, 0.225f)

        for (i in pixels.indices) {
            val pixel = pixels[i]
            val r = ((pixel shr 16) and 0xFF) / 255f
            val g = ((pixel shr 8) and 0xFF) / 255f
            val b = (pixel and 0xFF) / 255f

            data[i] = (r - mean[0]) / std[0]
            data[planeSize + i] = (g - mean[1]) / std[1]
            data[2 * planeSize + i] = (b - mean[2]) / std[2]
        }

        return OnnxTensor.createTensor(
            InferenceEngine.getEnv(), java.nio.FloatBuffer.wrap(data),
            longArrayOf(1L, 3L, h.toLong(), w.toLong())
        )
    }

    /**
     * Softmax 解码：argmax → label + confidence
     */
    private fun softmaxScores(tensor: OnnxTensor): FloatArray? {
        val shape = tensor.info.shape
        val data = tensor.floatBuffer

        // 处理 [1, num_classes] 或 [num_classes] 两种格式
        val numClasses = if (shape.size >= 2) shape[1].toInt() else shape[0].toInt()
        if (numClasses != cnyLabels.size) return null

        // Softmax 归一化
        val scores = FloatArray(numClasses)
        var sumExp = 0f
        var maxRaw = Float.NEGATIVE_INFINITY

        // 先找最大值避免数值溢出
        for (i in 0 until numClasses) {
            if (data[i] > maxRaw) maxRaw = data[i]
        }

        for (i in 0 until numClasses) {
            scores[i] = exp(data[i] - maxRaw)
            sumExp += scores[i]
        }

        for (i in 0 until numClasses) {
            scores[i] /= sumExp
        }
        return scores
    }

    private fun banknoteCrop(bitmap: Bitmap, heightScale: Float): Bitmap {
        val crop = CurrencyFraming.centralBanknoteCrop(bitmap.width, bitmap.height, heightScale)
        return Bitmap.createBitmap(bitmap, crop.left, crop.top, crop.width, crop.height)
    }

    fun toSpeechText(result: CurrencyResult): String {
        val version = if (result.isOldVersion) "旧版" else ""
        return "$version${result.denomination}"
    }

    fun release() {
        clsEngine?.close(); clsEngine = null
        cnyLabels = emptyList()
        isLoaded = false
    }
}
