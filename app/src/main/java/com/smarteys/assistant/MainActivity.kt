package com.smarteys.assistant

import android.Manifest
import android.content.pm.PackageManager
import android.os.Bundle
import android.view.MotionEvent
import android.view.GestureDetector
import android.widget.Toast
import androidx.appcompat.app.AppCompatActivity
import androidx.camera.view.PreviewView
import androidx.core.app.ActivityCompat
import androidx.core.content.ContextCompat
import androidx.core.view.GestureDetectorCompat
import androidx.lifecycle.lifecycleScope
import com.smarteys.assistant.camera.CameraManager
import com.smarteys.assistant.scene.SceneAnalyzer
import com.smarteys.assistant.scene.SceneMode
import com.smarteys.assistant.voice.TTSManager
import com.smarteys.assistant.voice.VoiceInputManager
import com.smarteys.assistant.utils.AnalysisGate
import com.smarteys.assistant.utils.ProximityVibrator
import kotlinx.coroutines.*
import kotlinx.coroutines.flow.collectLatest
import kotlinx.coroutines.flow.first

/**
 * 主 Activity —— 应用唯一入口。
 * 管理相机预览、语音交互、场景分析的全生命周期。
 *
 * 交互设计：
 * - 双击：切换简洁/详细模式
 * - 上滑/下滑：调节音量（通过系统音量键实现）
 * - 长按：重复播报
 * - 语音指令：切换场景模式
 */
class MainActivity : AppCompatActivity() {

    private lateinit var previewView: PreviewView
    private lateinit var cameraManager: CameraManager
    private lateinit var sceneAnalyzer: SceneAnalyzer
    private lateinit var ttsManager: TTSManager
    private lateinit var voiceInputManager: VoiceInputManager
    private lateinit var gestureDetector: GestureDetectorCompat
    private val analysisGate = AnalysisGate(500L)
    private lateinit var proximityVibrator: ProximityVibrator
    private var appInitialized = false
    private var activityVisible = false
    private var voiceConfigured = false
    @Volatile private var voiceCommandActive = false

    private val PERMISSION_REQUEST_CODE = 100

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)

        previewView = findViewById(R.id.preview_view)
        gestureDetector = GestureDetectorCompat(this, GestureListener())
        previewView.isClickable = true
        previewView.setOnTouchListener { view, event ->
            val handled = gestureDetector.onTouchEvent(event)
            if (event.action == MotionEvent.ACTION_UP) view.performClick()
            handled
        }

        // 初始化各模块
        sceneAnalyzer = SceneAnalyzer(this)
        ttsManager = TTSManager(this)
        voiceInputManager = VoiceInputManager(this)
        cameraManager = CameraManager(this, previewView)
        proximityVibrator = ProximityVibrator(this)

        // 检查权限
        if (hasCameraPermission() && hasMicrophonePermission()) {
            initializeApp()
        } else {
            val missingPermissions = buildList {
                if (!hasCameraPermission()) add(Manifest.permission.CAMERA)
                if (!hasMicrophonePermission()) add(Manifest.permission.RECORD_AUDIO)
            }.toTypedArray()
            ActivityCompat.requestPermissions(this, missingPermissions, PERMISSION_REQUEST_CODE)
        }
    }

    private fun hasCameraPermission() = ContextCompat.checkSelfPermission(
        this, Manifest.permission.CAMERA
    ) == PackageManager.PERMISSION_GRANTED

    private fun hasMicrophonePermission() = ContextCompat.checkSelfPermission(
        this, Manifest.permission.RECORD_AUDIO
    ) == PackageManager.PERMISSION_GRANTED

    override fun onRequestPermissionsResult(
        requestCode: Int,
        permissions: Array<out String>,
        grantResults: IntArray
    ) {
        super.onRequestPermissionsResult(requestCode, permissions, grantResults)
        if (requestCode == PERMISSION_REQUEST_CODE) {
            if (hasCameraPermission()) {
                initializeApp()
            } else {
                Toast.makeText(this, "需要相机权限才能识别周围环境", Toast.LENGTH_LONG).show()
                finish()
            }
        }
    }

    private fun initializeApp() {
        if (appInitialized) return
        appInitialized = true
        lifecycleScope.launch {
            // 先准备交互能力，再加载耗时且占内存的视觉模型。
            val ttsOk = ttsManager.initialize().fold(
                onSuccess = { true },
                onFailure = { e ->
                    Toast.makeText(this@MainActivity, e.message ?: "语音引擎初始化失败", Toast.LENGTH_LONG).show()
                    false
                }
            )

            // 语音控制与视觉模型相互独立。不要等待全部 ONNX Session 建图完成，
            // 否则启动后的十几秒内界面虽已显示，唤醒词却尚未开始监听。
            if (hasMicrophonePermission()) {
                configureVoiceCommandsIfNeeded()
                // Vosk 与多个 ONNX Session 同时加载会争抢大量 CPU/内存，部分手机上
                // 会让唤醒模型长期停在词图加载阶段。优先等监听真正就绪。
                withTimeoutOrNull(10_000L) {
                    voiceInputManager.state.first { state ->
                        state == VoiceInputManager.State.LISTENING ||
                            state == VoiceInputManager.State.ERROR
                    }
                }
            } else if (ttsOk) {
                ttsManager.speakAfterCurrent("麦克风未授权，语音控制不可用")
            }

            sceneAnalyzer.initialize().fold(
                onSuccess = {
                    if (ttsOk) {
                        // 监听器会紧接着启动，启动播报中不要包含唤醒词，避免扬声器声音误触发自身。
                        ttsManager.speak(
                            "助手已就绪，当前为通用模式。识别结果仅供辅助，出行请继续使用盲杖或导盲犬",
                            TTSManager.SpeechPriority.HIGH
                        )
                    } else {
                        Toast.makeText(this@MainActivity, "模型已就绪（语音不可用）", Toast.LENGTH_SHORT).show()
                    }
                },
                onFailure = { error ->
                    if (ttsOk) {
                        ttsManager.speak(
                            error.message ?: "模型加载失败，部分功能不可用",
                            TTSManager.SpeechPriority.HIGH
                        )
                    } else {
                        Toast.makeText(
                            this@MainActivity,
                            error.message ?: "模型加载失败，语音也初始化失败",
                            Toast.LENGTH_LONG
                        ).show()
                    }
                }
            )

            // 设置帧回调 → 场景分析 → 语音播报
            setupFramePipeline()

            cameraManager.onError = { error ->
                runOnUiThread {
                    Toast.makeText(this@MainActivity, error.message ?: "相机启动失败", Toast.LENGTH_LONG).show()
                    ttsManager.speakAfterCurrent("相机启动失败，请检查相机权限")
                }
            }
            cameraManager.targetFps = 2
            cameraManager.start()

        }

        // 监听场景模式切换（仅响应显式切换，不响应初始发射）
        lifecycleScope.launch {
            var isFirstEmission = true
            sceneAnalyzer.modeFlow.collectLatest { mode ->
                if (isFirstEmission) {
                    isFirstEmission = false
                    return@collectLatest  // 跳过 StateFlow 初始值，避免启动时多余播报
                }
                val announcement = when (mode) {
                    SceneMode.CROSSING -> "已切换到过马路模式。仅供辅助，请确认行人信号并结合盲杖、导盲犬和现场路况"
                    else -> "已切换到${mode.displayName}"
                }
                ttsManager.speakAfterCurrent(announcement)
            }
        }
    }

    /**
     * 帧处理流水线：摄像头帧 → 场景分析 → TTS播报
     * 加入帧节流：每秒最多分析一次，避免每帧都触发播报。
     */
    private fun setupFramePipeline() {
        cameraManager.onFrameAvailable = frameCallback@{ bitmap ->
            if (voiceCommandActive) {
                bitmap.recycle()
                return@frameCallback
            }
            val now = System.currentTimeMillis()
            if (!analysisGate.tryAcquire(now)) {
                bitmap.recycle()
                return@frameCallback
            }

            lifecycleScope.launch(Dispatchers.Default) {
                try {
                    val result = sceneAnalyzer.analyze(bitmap)
                    // 推理期间可能刚好检测到唤醒词；此时丢弃该帧全部结果。
                    if (voiceCommandActive) return@launch
                    if (result.hasCloseObstacle) proximityVibrator.alert()
                    if (result.speechText.isNotBlank()) {
                        val priority = when (result.mode) {
                            SceneMode.CROSSING, SceneMode.PAYMENT -> TTSManager.SpeechPriority.HIGH
                            else -> if (result.hasCloseObstacle) TTSManager.SpeechPriority.HIGH
                                else TTSManager.SpeechPriority.NORMAL
                        }
                        withContext(Dispatchers.Main) {
                            ttsManager.speak(result.speechText, priority)
                        }
                    }
                } catch (e: Exception) {
                    withContext(Dispatchers.Main) {
                        Toast.makeText(this@MainActivity, e.message ?: "识别失败", Toast.LENGTH_SHORT).show()
                    }
                } finally {
                    bitmap.recycle()
                    analysisGate.release()
                }
            }
        }
    }

    /**
     * 语音指令处理。
     */
    private fun setupVoiceCommands() {
        voiceInputManager.onWakeWordDetected = {
            // 唤醒后，场景推理和所有播报立即停止，只监听用户的新指令。
            voiceCommandActive = true
            ttsManager.pauseForVoiceCommand()
            ttsManager.speakWakePrompt("我在，请说") {
                voiceInputManager.beginCommandRecognition()
            }
        }
        voiceInputManager.onCommandSessionFinished = {
            voiceCommandActive = false
        }
        voiceInputManager.onCommandRecognized = { command ->
            lifecycleScope.launch {
                when (command.intent) {
                    VoiceInputManager.Intent.MODE_GENERAL -> switchMode(SceneMode.GENERAL)
                    VoiceInputManager.Intent.MODE_CROSSING -> switchMode(SceneMode.CROSSING)
                    VoiceInputManager.Intent.MODE_READING -> switchMode(SceneMode.READING)
                    VoiceInputManager.Intent.MODE_PAYMENT -> switchMode(SceneMode.PAYMENT)
                    VoiceInputManager.Intent.MODE_FINDING,
                    VoiceInputManager.Intent.FIND_OBJECT -> switchMode(SceneMode.FINDING)
                    VoiceInputManager.Intent.REPEAT -> {
                        if (!ttsManager.repeatLast()) ttsManager.speakImmediately("暂无可重复的播报")
                    }
                    VoiceInputManager.Intent.HELP -> {
                        ttsManager.speakImmediately(
                            "可用指令：通用模式、过马路、读一读、看钱、找东西、再说一遍、详细描述、帮助"
                        )
                    }
                    VoiceInputManager.Intent.DESCRIBE -> {
                        if (ttsManager.config.useSimplifiedMode) ttsManager.toggleMode()
                        ttsManager.speakImmediately("已切换到详细模式")
                    }
                    VoiceInputManager.Intent.UNKNOWN -> {
                        ttsManager.speak("未识别的指令", TTSManager.SpeechPriority.LOW)
                    }
                }
            }
        }
    }

    /** 用户从系统设置补授麦克风权限后，无需重启应用即可恢复语音控制。 */
    private fun configureVoiceCommandsIfNeeded() {
        if (voiceConfigured || !hasMicrophonePermission()) return
        setupVoiceCommands()
        voiceInputManager.onError = { message ->
            runOnUiThread {
                Toast.makeText(this@MainActivity, message, Toast.LENGTH_LONG).show()
            }
        }
        voiceConfigured = true
        if (activityVisible) voiceInputManager.startListening()
    }

    /**
     * 手势交互 —— 盲人友好大区域手势。
     */
    override fun onTouchEvent(event: MotionEvent): Boolean {
        return gestureDetector.onTouchEvent(event) || super.onTouchEvent(event)
    }

    private inner class GestureListener : GestureDetector.SimpleOnGestureListener() {
        override fun onDown(e: MotionEvent): Boolean = true

        override fun onDoubleTap(e: MotionEvent): Boolean {
            val simplified = ttsManager.toggleMode()
            ttsManager.speakImmediately(
                if (simplified) "已切换到简洁模式" else "已切换到详细模式"
            )
            return true
        }

        override fun onLongPress(e: MotionEvent) {
            if (!ttsManager.repeatLast()) ttsManager.speakImmediately("暂无可重复的播报")
        }
    }

    private fun switchMode(mode: SceneMode) {
        if (sceneAnalyzer.getCurrentMode() == mode) {
            ttsManager.speakImmediately("当前已是${mode.displayName}")
            return
        }
        // Do not force the torch in payment mode: close-range banknotes easily
        // develop glare that hides denomination features.
        cameraManager.toggleFlash(false)
        sceneAnalyzer.switchMode(mode)
    }

    override fun onStart() {
        super.onStart()
        activityVisible = true
        if (appInitialized && !voiceConfigured && hasMicrophonePermission()) {
            configureVoiceCommandsIfNeeded()
        }
        if (voiceConfigured && hasMicrophonePermission()) voiceInputManager.startListening()
    }

    override fun onStop() {
        activityVisible = false
        if (appInitialized) voiceInputManager.stopListening()
        super.onStop()
    }

    override fun onDestroy() {
        cameraManager.toggleFlash(false)
        cameraManager.stop()
        sceneAnalyzer.release()
        voiceInputManager.stopListening()
        ttsManager.release()
        super.onDestroy()
    }
}
