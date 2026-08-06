package com.smarteys.assistant.camera

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.ImageFormat
import android.graphics.Matrix
import android.graphics.Rect
import android.graphics.YuvImage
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
import java.io.ByteArrayOutputStream
import java.nio.ByteBuffer
import java.util.concurrent.Executors
import android.util.Log

/**
 * CameraX 相机管理器。
 * 将 YUV_420_888 帧按真实 rowStride / pixelStride 转换为朝上的 RGB Bitmap，供推理使用。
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
                .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_YUV_420_888)
                .build()
                .also { analysis ->
                    analysis.setAnalyzer(cameraExecutor, FrameAnalyzer { bitmap ->
                        onFrameAvailable?.invoke(bitmap) ?: bitmap.recycle()
                    })
                }

            try {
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
            if (imageProxy.planes.size < 3) return null

            val nv21 = yuv420888ToNv21(imageProxy)
            val yuvImage = YuvImage(
                nv21,
                ImageFormat.NV21,
                imageProxy.width,
                imageProxy.height,
                null
            )
            val output = ByteArrayOutputStream()
            if (!yuvImage.compressToJpeg(
                    Rect(0, 0, imageProxy.width, imageProxy.height),
                    JPEG_QUALITY,
                    output
                )
            ) return null

            val jpeg = output.toByteArray()
            val bitmap = BitmapFactory.decodeByteArray(jpeg, 0, jpeg.size) ?: return null
            return rotateBitmap(bitmap, imageProxy.imageInfo.rotationDegrees)
        }

        /**
         * YUV_420_888 的各平面可能带行填充或像素间隔。逐像素读取能避免设备相关的花屏和误检。
         */
        private fun yuv420888ToNv21(imageProxy: ImageProxy): ByteArray {
            val width = imageProxy.width
            val height = imageProxy.height
            val output = ByteArray(width * height + width * height / 2)
            val planes = imageProxy.planes

            copyLumaPlane(planes[0], width, height, output)

            val chromaWidth = (width + 1) / 2
            val chromaHeight = (height + 1) / 2
            val uPlane = planes[1]
            val vPlane = planes[2]
            var outputIndex = width * height
            for (row in 0 until chromaHeight) {
                for (column in 0 until chromaWidth) {
                    output[outputIndex++] = byteAt(vPlane, row, column)
                    output[outputIndex++] = byteAt(uPlane, row, column)
                }
            }
            return output
        }

        private fun copyLumaPlane(
            plane: ImageProxy.PlaneProxy,
            width: Int,
            height: Int,
            output: ByteArray
        ) {
            var outputIndex = 0
            for (row in 0 until height) {
                for (column in 0 until width) {
                    output[outputIndex++] = byteAt(plane, row, column)
                }
            }
        }

        private fun byteAt(plane: ImageProxy.PlaneProxy, row: Int, column: Int): Byte {
            val buffer: ByteBuffer = plane.buffer
            val index = buffer.position() + row * plane.rowStride + column * plane.pixelStride
            return buffer.get(index)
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
        const val JPEG_QUALITY = 90
    }
}
