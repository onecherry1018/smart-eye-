package com.smarteys.assistant.camera

import android.graphics.Bitmap
import android.graphics.Matrix
import androidx.camera.core.AspectRatio
import androidx.camera.core.Camera
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageProxy
import androidx.camera.core.Preview
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.core.content.ContextCompat
import androidx.lifecycle.LifecycleOwner
import java.util.concurrent.Executors
import android.util.Log

/**
 * CameraX 相机管理器。
 * 使用 CameraX 的原生帧转换，避免逐像素 YUV 拷贝和 JPEG 编解码延迟。
 */
class CameraManager(
    private val lifecycleOwner: LifecycleOwner,
    private val previewView: PreviewView
) {
    private val cameraExecutor = Executors.newSingleThreadExecutor()
    private var camera: Camera? = null
    private var cameraProvider: ProcessCameraProvider? = null

    /** 帧处理回调 —— 每帧 Bitmap 传入分析流水线。调用方负责回收 Bitmap。 */
    var onFrameAvailable: ((Bitmap) -> Unit)? = null
    var onError: ((Throwable) -> Unit)? = null

    var targetFps: Int = 1
        set(value) {
            field = value.coerceIn(1, 30)
        }

    private var lastFrameTime = 0L

    fun start() {
        val cameraProviderFuture = ProcessCameraProvider.getInstance(previewView.context)
        cameraProviderFuture.addListener({
            try {
                val cameraProvider = cameraProviderFuture.get()
                this.cameraProvider = cameraProvider
                val targetRotation = previewView.display.rotation

                val preview = Preview.Builder()
                    .setTargetAspectRatio(AspectRatio.RATIO_16_9)
                    .setTargetRotation(targetRotation)
                    .build()
                    .also { it.setSurfaceProvider(previewView.surfaceProvider) }

                val imageAnalysis = ImageAnalysis.Builder()
                    .setTargetAspectRatio(AspectRatio.RATIO_16_9)
                    .setTargetRotation(targetRotation)
                    .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                    .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888)
                    .build()
                    .also { analysis ->
                        analysis.setAnalyzer(cameraExecutor, FrameAnalyzer { bitmap ->
                            onFrameAvailable?.invoke(bitmap) ?: bitmap.recycle()
                        })
                    }

                cameraProvider.unbindAll()
                camera = cameraProvider.bindToLifecycle(
                    lifecycleOwner,
                    CameraSelector.DEFAULT_BACK_CAMERA,
                    preview,
                    imageAnalysis
                )
            } catch (e: Exception) {
                Log.e(TAG, "绑定相机失败", e)
                onError?.invoke(e)
            }
        }, ContextCompat.getMainExecutor(previewView.context))
    }

    /** 启用/禁用闪光灯（付款模式下用于照亮纸币）。 */
    fun toggleFlash(enable: Boolean) {
        camera?.cameraControl?.enableTorch(enable)
    }

    fun stop() {
        cameraProvider?.unbindAll()
        cameraProvider = null
        camera = null
        cameraExecutor.shutdown()
    }

    private inner class FrameAnalyzer(
        private val onBitmap: (Bitmap) -> Unit
    ) : ImageAnalysis.Analyzer {

        override fun analyze(imageProxy: ImageProxy) {
            try {
                val now = System.currentTimeMillis()
                if (now - lastFrameTime < 1_000L / targetFps) return
                lastFrameTime = now

                imageProxyToBitmap(imageProxy)?.let(onBitmap)
            } finally {
                imageProxy.close()
            }
        }

        private fun imageProxyToBitmap(imageProxy: ImageProxy): Bitmap? {
            return runCatching {
                rotateBitmap(imageProxy.toBitmap(), imageProxy.imageInfo.rotationDegrees)
            }.onFailure { error ->
                Log.e(TAG, "相机帧转换失败", error)
            }.getOrNull()
        }

        private fun rotateBitmap(bitmap: Bitmap, degrees: Int): Bitmap {
            if (degrees == 0) return bitmap
            val matrix = Matrix().apply { postRotate(degrees.toFloat()) }
            return Bitmap.createBitmap(bitmap, 0, 0, bitmap.width, bitmap.height, matrix, true)
                .also { if (it !== bitmap) bitmap.recycle() }
        }
    }

    private companion object {
        const val TAG = "CameraManager"
    }
}
