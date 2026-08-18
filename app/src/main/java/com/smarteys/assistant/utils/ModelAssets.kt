package com.smarteys.assistant.utils

import android.content.Context
import java.io.File
import java.io.FileOutputStream

/**
 * 模型资源管理器
 * 首次启动时将 assets 下的模型/标签/字典复制到 context.filesDir，
 * 提供统一路径获取方法。
 */
object ModelAssets {
    private var prepared = false

    /** 模型清单 */
    private val modelFiles = listOf(
        "models/ch_PP-OCRv4_det.onnx",
        "models/ch_PP-OCRv4_rec.onnx",
        "models/ch_ppocr_mobile_v2.0_cls.onnx",
        "models/currency_mobilenet_v4.onnx",
        "models/object_yolov8n.onnx",
        "models/traffic_light_yolo_nano.onnx"
    )

    private val labelFiles = listOf(
        "labels/coco_labels.txt",
        "labels/traffic_light_labels.txt",
        "labels/currency_labels.txt"
    )

    private val ocrFiles = listOf(
        "ocr/ppocr_keys_v1.txt"
    )

    /**
     * 准备所有资源（幂等，只执行一次）。
     * 建议在 Application.onCreate 或 MainActivity 初始化时调用一次。
     */
    @Synchronized
    fun prepare(context: Context) {
        if (prepared) return
        val targetDir = context.filesDir

        for (file in modelFiles) {
            copyAsset(context, file, File(targetDir, file))
        }
        for (file in labelFiles) {
            copyAsset(context, file, File(targetDir, file))
        }
        for (file in ocrFiles) {
            copyAsset(context, file, File(targetDir, file))
        }
        prepared = true
    }

    private fun copyAsset(context: Context, assetPath: String, destFile: File) {
        // open() 同时适用于 APK 中压缩和未压缩的资源；资源缺失时直接抛错给初始化层。
        val assetSize = context.assets.open(assetPath).use { it.available().toLong() }

        if (destFile.exists() && destFile.length() == assetSize) return

        destFile.parentFile?.mkdirs()
        val tempFile = File(destFile.parentFile, "${destFile.name}.copying")
        context.assets.open(assetPath).use { input ->
            FileOutputStream(tempFile, false).use { output ->
                input.copyTo(output)
                output.fd.sync()
            }
        }
        check(tempFile.length() == assetSize) { "模型资源复制不完整：$assetPath" }
        if (destFile.exists() && !destFile.delete()) {
            tempFile.delete()
            error("无法替换旧模型资源：$assetPath")
        }
        if (!tempFile.renameTo(destFile)) {
            tempFile.delete()
            error("无法安装模型资源：$assetPath")
        }
    }

    /** 获取模型路径（相对于 filesDir） */
    fun getModelPath(context: Context, modelName: String): String {
        return File(context.filesDir, "models/$modelName").absolutePath
    }

    /** 获取标签文件路径 */
    fun getLabelPath(context: Context, labelName: String): String {
        return File(context.filesDir, "labels/$labelName").absolutePath
    }

    /** 获取 OCR 字典路径 */
    fun getOcrDictPath(context: Context, dictName: String): String {
        return File(context.filesDir, "ocr/$dictName").absolutePath
    }
}
