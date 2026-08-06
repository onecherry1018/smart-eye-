package com.smarteys.assistant.inference

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtSession
import android.content.Context
import android.graphics.Bitmap
import android.graphics.Rect
import com.smarteys.assistant.utils.ModelAssets
import com.smarteys.assistant.utils.OcrImageSizing
import kotlinx.coroutines.*

/**
 * OCR 文字识别引擎。
 * 基于 PaddleOCR Mobile（PP-OCRv4）的 ONNX 导出模型。
 * 包含：文本检测(DB) → 方向分类 → 文本识别(CRNN) 三阶段流水线。
 */
class OCREngine(private val context: Context) {

    data class TextBlock(
        val text: String,
        val confidence: Float,
        val boundingBox: Rect
    )

    private var detEngine: InferenceEngine? = null
    private var clsEngine: InferenceEngine? = null
    private var recEngine: InferenceEngine? = null
    private var isLoaded = false

    // 模型输入输出名称（运行时动态获取）
    private var detInputName = "x"
    private var clsInputName = "x"
    private var recInputName = "x"

    // 输入尺寸
    private var detInputSize = 640
    private var clsWidth = 192
    private var clsHeight = 48
    private var recWidth = 320
    private var recHeight = 48

    // 字符字典
    private val charDict = mutableListOf<String>()

    suspend fun load(): Result<Unit> = withContext(Dispatchers.IO) {
        runCatching {
            ModelAssets.prepare(context)

            detEngine = InferenceEngine.create(context, InferenceEngine.Config(
                modelPath = ModelAssets.getModelPath(context, "ch_PP-OCRv4_det.onnx"),
                useGPU = true
            ))
            clsEngine = InferenceEngine.create(context, InferenceEngine.Config(
                modelPath = ModelAssets.getModelPath(context, "ch_ppocr_mobile_v2.0_cls.onnx"),
                useGPU = false
            ))
            recEngine = InferenceEngine.create(context, InferenceEngine.Config(
                modelPath = ModelAssets.getModelPath(context, "ch_PP-OCRv4_rec.onnx"),
                useGPU = true
            ))

            // 动态获取输入名称
            detEngine?.getInputInfo()?.keys?.firstOrNull()?.let { detInputName = it }
            clsEngine?.getInputInfo()?.keys?.firstOrNull()?.let { clsInputName = it }
            recEngine?.getInputInfo()?.keys?.firstOrNull()?.let { recInputName = it }

            // 加载字典
            val dictPath = ModelAssets.getOcrDictPath(context, "ppocr_keys_v1.txt")
            java.io.File(dictPath).bufferedReader().use { reader ->
                reader.forEachLine { line ->
                    if (line.isNotBlank()) charDict.add(line.trim())
                }
            }

            isLoaded = true
        }
    }

    suspend fun recognize(bitmap: Bitmap): List<TextBlock> = withContext(Dispatchers.IO) {
        if (!isLoaded) return@withContext emptyList()

        val textBoxes = detectTextRegions(bitmap)
        if (textBoxes.isEmpty()) return@withContext emptyList()

        val results = textBoxes.map { box ->
            val cropped = cropBitmap(bitmap, box)
            val direction = classifyDirection(cropped)
            val rotatedCropped = if (direction == 180) rotateBitmap(cropped, 180f) else cropped
            val text = recognizeText(rotatedCropped)
            cropped.recycle()
            if (direction == 180) rotatedCropped.recycle()
            TextBlock(text.first, text.second, box)
        }

        results.sortedWith(compareBy({ it.boundingBox.top / 50 }, { it.boundingBox.left }))
    }

    // ========== 阶段1：DB 文本检测 ==========

    private fun detectTextRegions(bitmap: Bitmap): List<Rect> {
        val boxes = mutableListOf<Rect>()
        val engine = detEngine ?: return boxes

        try {
            val (detWidth, detHeight) = OcrImageSizing.detectorSize(
                bitmap.width, bitmap.height, detInputSize
            )
            val scaled = Bitmap.createScaledBitmap(bitmap, detWidth, detHeight, true)
            val inputTensor = preprocessDB(scaled)
            scaled.recycle()

            inputTensor.use { tensor ->
                val res = engine.run(mapOf(detInputName to tensor)).getOrNull() ?: return@use
                res.use resultUse@ {
                    val outputName = engine.getOutputInfo().keys.firstOrNull() ?: return@resultUse
                    val probMap = it.get(outputName).orElse(null) as? OnnxTensor ?: return@resultUse
                    boxes.addAll(postprocessDB(probMap, bitmap.width, bitmap.height))
                }
            }
        } catch (e: Exception) {
            e.printStackTrace()
        }
        return boxes
    }

    private fun preprocessDB(bitmap: Bitmap): OnnxTensor {
        val w = bitmap.width; val h = bitmap.height
        val pixels = IntArray(w * h)
        bitmap.getPixels(pixels, 0, w, 0, 0, w, h)

        // DB 模型输入: NCHW, BGR 格式, 归一化
        val data = FloatArray(3 * w * h)
        val planeSize = w * h
        val mean = floatArrayOf(0.485f, 0.456f, 0.406f)
        val std = floatArrayOf(0.229f, 0.224f, 0.225f)

        for (i in pixels.indices) {
            val pixel = pixels[i]
            val r = ((pixel shr 16) and 0xFF) / 255f
            val g = ((pixel shr 8) and 0xFF) / 255f
            val b = (pixel and 0xFF) / 255f

            // PaddleOCR 预处理基于 OpenCV BGR：均值和方差按 B、G、R 顺序应用。
            data[i] = (b - mean[0]) / std[0]
            data[planeSize + i] = (g - mean[1]) / std[1]
            data[2 * planeSize + i] = (r - mean[2]) / std[2]
        }

        return OnnxTensor.createTensor(
            InferenceEngine.getEnv(), java.nio.FloatBuffer.wrap(data),
            longArrayOf(1L, 3L, h.toLong(), w.toLong())
        )
    }

    private fun postprocessDB(probTensor: OnnxTensor, origW: Int, origH: Int): List<Rect> {
        val shape = probTensor.info.shape  // [1, 1, H, W]
        val mapH = if (shape.size >= 4) shape[2].toInt() else 0
        val mapW = if (shape.size >= 4) shape[3].toInt() else 0
        if (mapH == 0 || mapW == 0) return emptyList()

        val data = probTensor.floatBuffer
        val threshold = 0.3f
        val scaleX = origW.toFloat() / mapW
        val scaleY = origH.toFloat() / mapH

        // 阈值化 + 连通域检测
        val visited = BooleanArray(mapH * mapW)
        val boxes = mutableListOf<Rect>()

        // 8方向连通域
        val dx = intArrayOf(-1, 0, 1, -1, 1, -1, 0, 1)
        val dy = intArrayOf(-1, -1, -1, 0, 0, 1, 1, 1)

        for (y in 0 until mapH) {
            for (x in 0 until mapW) {
                val idx = y * mapW + x
                if (visited[idx] || data[idx] < threshold) continue

                // BFS 找连通域
                var minX = x; var maxX = x
                var minY = y; var maxY = y
                var count = 0
                val queue = ArrayDeque<Int>()
                queue.addLast(idx)
                visited[idx] = true

                while (queue.isNotEmpty() && count < 5000) {
                    val cur = queue.removeFirst()
                    val cx = cur % mapW; val cy = cur / mapW
                    count++

                    if (cx < minX) minX = cx
                    if (cx > maxX) maxX = cx
                    if (cy < minY) minY = cy
                    if (cy > maxY) maxY = cy

                    for (d in dx.indices) {
                        val nx = cx + dx[d]; val ny = cy + dy[d]
                        if (nx in 0 until mapW && ny in 0 until mapH) {
                            val nidx = ny * mapW + nx
                            if (!visited[nidx] && data[nidx] >= threshold) {
                                visited[nidx] = true
                                queue.addLast(nidx)
                            }
                        }
                    }
                }

                // 过滤过小的区域（< 10 像素）
                val bw = maxX - minX + 1
                val bh = maxY - minY + 1
                if (bw < 3 || bh < 3 || count < 10) continue

                // 稍微扩展边界（10% padding）
                val padX = (bw * 0.1f).toInt().coerceAtLeast(1)
                val padY = (bh * 0.1f).toInt().coerceAtLeast(1)

                val left = ((minX - padX).coerceAtLeast(0) * scaleX).toInt()
                val top = ((minY - padY).coerceAtLeast(0) * scaleY).toInt()
                val right = ((maxX + padX + 1).coerceAtMost(mapW) * scaleX).toInt()
                val bottom = ((maxY + padY + 1).coerceAtMost(mapH) * scaleY).toInt()

                boxes.add(Rect(left, top, right.coerceAtMost(origW), bottom.coerceAtMost(origH)))
            }
        }

        return boxes
    }

    // ========== 阶段2：方向分类 ==========

    private fun classifyDirection(bitmap: Bitmap): Int {
        val engine = clsEngine ?: return 0
        try {
            val scaled = Bitmap.createScaledBitmap(bitmap, clsWidth, clsHeight, true)
            val inputTensor = preprocessCls(scaled)
            scaled.recycle()

            inputTensor.use { tensor ->
                val res = engine.run(mapOf(clsInputName to tensor)).getOrNull() ?: return@use
                res.use resultUse@ {
                    val outputName = engine.getOutputInfo().keys.firstOrNull() ?: return@resultUse
                    val output = it.get(outputName).orElse(null) as? OnnxTensor ?: return@resultUse
                    val fb = output.floatBuffer
                    // softmax 输出 [prob_0°, prob_180°]
                    val prob0 = fb[0]
                    val prob180 = if (fb.limit() > 1) fb[1] else 0f
                    return if (prob180 > prob0) 180 else 0
                }
            }
        } catch (e: Exception) {
            e.printStackTrace()
        }
        return 0
    }

    private fun preprocessCls(bitmap: Bitmap): OnnxTensor {
        val w = bitmap.width; val h = bitmap.height
        val pixels = IntArray(w * h)
        bitmap.getPixels(pixels, 0, w, 0, 0, w, h)

        val data = FloatArray(3 * w * h)
        val planeSize = w * h
        val mean = floatArrayOf(0.5f, 0.5f, 0.5f)
        val std = floatArrayOf(0.5f, 0.5f, 0.5f)

        for (i in pixels.indices) {
            val pixel = pixels[i]
            val r = ((pixel shr 16) and 0xFF) / 255f
            val g = ((pixel shr 8) and 0xFF) / 255f
            val b = (pixel and 0xFF) / 255f

            data[i] = (b - mean[0]) / std[0]
            data[planeSize + i] = (g - mean[1]) / std[1]
            data[2 * planeSize + i] = (r - mean[2]) / std[2]
        }

        return OnnxTensor.createTensor(
            InferenceEngine.getEnv(), java.nio.FloatBuffer.wrap(data),
            longArrayOf(1L, 3L, h.toLong(), w.toLong())
        )
    }

    // ========== 阶段3：CRNN 文字识别 ==========

    private fun recognizeText(bitmap: Bitmap): Pair<String, Float> {
        val engine = recEngine ?: return Pair("", 0f)
        try {
            // PP-OCRv4 识别模型固定高度为 48，宽度动态。
            val ratio = bitmap.width.toFloat() / bitmap.height.toFloat()
            val newW = (recHeight * ratio).toInt().coerceIn(8, recWidth)
            val scaled = Bitmap.createScaledBitmap(bitmap, newW, recHeight, true)

            val inputTensor = preprocessRec(scaled)
            scaled.recycle()

            inputTensor.use { tensor ->
                val res = engine.run(mapOf(recInputName to tensor)).getOrNull() ?: return@use
                res.use resultUse@ {
                    val outputName = engine.getOutputInfo().keys.firstOrNull() ?: return@resultUse
                    val output = it.get(outputName).orElse(null) as? OnnxTensor ?: return@resultUse
                    return ctcDecode(output)
                }
            }
        } catch (e: Exception) {
            e.printStackTrace()
        }
        return Pair("", 0f)
    }

    private fun preprocessRec(bitmap: Bitmap): OnnxTensor {
        val w = bitmap.width; val h = bitmap.height
        val pixels = IntArray(w * h)
        bitmap.getPixels(pixels, 0, w, 0, 0, w, h)

        val data = FloatArray(3 * w * h)
        val planeSize = w * h
        val mean = floatArrayOf(0.5f, 0.5f, 0.5f)
        val std = floatArrayOf(0.5f, 0.5f, 0.5f)

        for (i in pixels.indices) {
            val pixel = pixels[i]
            val r = ((pixel shr 16) and 0xFF) / 255f
            val g = ((pixel shr 8) and 0xFF) / 255f
            val b = (pixel and 0xFF) / 255f

            data[i] = (b - mean[0]) / std[0]
            data[planeSize + i] = (g - mean[1]) / std[1]
            data[2 * planeSize + i] = (r - mean[2]) / std[2]
        }

        return OnnxTensor.createTensor(
            InferenceEngine.getEnv(), java.nio.FloatBuffer.wrap(data),
            longArrayOf(1L, 3L, h.toLong(), w.toLong())
        )
    }

    /**
     * CTC 贪心解码
     * 输出 shape: [1, sequence_length, num_classes]
     * 空白字符为 class 0，有效字符从 class 1 开始对应 charDict[0]
     */
    private fun ctcDecode(tensor: OnnxTensor): Pair<String, Float> {
        val shape = tensor.info.shape
        val seqLen = shape[1].toInt()
        val numClasses = shape[2].toInt()
        val data = tensor.floatBuffer

        val sb = StringBuilder()
        var prevClass = -1
        var totalConf = 0f
        var charCount = 0

        for (t in 0 until seqLen) {
            val offset = t * numClasses

            // 找当前帧最大概率的类别
            var maxIdx = 0
            var maxVal = data[offset]
            for (c in 1 until numClasses) {
                val v = data[offset + c]
                if (v > maxVal) {
                    maxVal = v
                    maxIdx = c
                }
            }

            // softmax 近似（取 exp 做归一化可提高精度，这里用原始值做近似）
            if (maxIdx > 0 && maxIdx != prevClass && maxIdx - 1 < charDict.size) {
                sb.append(charDict[maxIdx - 1])
                totalConf += maxVal
                charCount++
            }
            prevClass = maxIdx
        }

        val avgConf = if (charCount > 0) totalConf / charCount else 0f
        return Pair(sb.toString(), avgConf.coerceIn(0f, 1f))
    }

    // ========== 工具方法 ==========

    private fun cropBitmap(src: Bitmap, rect: Rect): Bitmap {
        val clamped = Rect(
            rect.left.coerceIn(0, src.width - 1),
            rect.top.coerceIn(0, src.height - 1),
            rect.right.coerceIn(1, src.width),
            rect.bottom.coerceIn(1, src.height)
        )
        return Bitmap.createBitmap(src, clamped.left, clamped.top,
            clamped.width(), clamped.height())
    }

    private fun rotateBitmap(src: Bitmap, degrees: Float): Bitmap {
        val matrix = android.graphics.Matrix().apply { postRotate(degrees) }
        return Bitmap.createBitmap(src, 0, 0, src.width, src.height, matrix, true)
    }

    fun release() {
        detEngine?.close()
        clsEngine?.close()
        recEngine?.close()
        isLoaded = false
    }
}
