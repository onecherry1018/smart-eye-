package com.smarteys.assistant

import android.Manifest
import android.content.pm.PackageManager
import android.os.Bundle
import android.view.MotionEvent
import android.view.GestureDetector
import android.widget.TextView
import android.widget.Button
import android.widget.Toast
import androidx.appcompat.app.AppCompatActivity
import androidx.camera.view.PreviewView
import androidx.core.app.ActivityCompat
import androidx.core.content.ContextCompat
import androidx.core.view.GestureDetectorCompat
import androidx.core.view.ViewCompat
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
    private lateinit var modeText: TextView
    private lateinit var statusText: TextView
    private lateinit var speechText: TextView
    private val analysisGate = AnalysisGate(500L)
    private lateinit var proximityVibrator: ProximityVibrator
    private var appInitialized = false
    private var activityVisible = false
    private var voiceConfigured = false
    private lateinit var modeButtons: Map<SceneMode, Button>

    private val requestedPermissions = arrayOf(
        Manifest.permission.CAMERA,
        Manifest.permission.RECORD_AUDIO
    )
    private val PERMISSION_REQUEST_CODE = 100

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)

        previewView = findViewById(R.id.preview_view)
        modeText = findViewById(R.id.tv_mode)
        statusText = findViewById(R.id.tv_status)
        speechText = findViewById(R.id.tv_speech)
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
        setupAccessibleControls()

        // 检查权限
        if (hasCameraPermission()) {
            initializeApp()
        } else {
            ActivityCompat.requestPermissions(this, requestedPermissions, PERMISSION_REQUEST_CODE)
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
        if (requestCode == PERMISSION_REQUEST_CODE && hasCameraPermission()) {
            initializeApp()
        } else {
            Toast.makeText(this, "需要相机权限才能识别周围环境", Toast.LENGTH_LONG).show()
            finish()
        }
    }

    private fun initializeApp() {
        if (appInitialized) return
        appInitialized = true
        lifecycleScope.launch {
            // 并行初始化
            val ttsJob = async { ttsManager.initialize() }
            val sceneJob = async { sceneAnalyzer.initialize() }

            val ttsOk = ttsJob.await().fold(
                onSuccess = { true },
                onFailure = { e ->
                    Toast.makeText(this@MainActivity, e.message ?: "语音引擎初始化失败", Toast.LENGTH_LONG).show()
                    false
                }
            )

            sceneJob.await().fold(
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
                onFailure = {
                    if (ttsOk) {
                        ttsManager.speak("模型加载失败，部分功能不可用", TTSManager.SpeechPriority.HIGH)
                    } else {
                        Toast.makeText(this@MainActivity, "模型加载失败，语音也初始化失败", Toast.LENGTH_LONG).show()
                    }
                }
            )

            // 设置帧回调 → 场景分析 → 语音播报
            setupFramePipeline()

            cameraManager.onError = { error ->
                runOnUiThread {
                    statusText.text = "相机不可用"
                    Toast.makeText(this@MainActivity, error.message ?: "相机启动失败", Toast.LENGTH_LONG).show()
                    ttsManager.speakImmediately("相机启动失败，请检查相机权限")
                }
            }
            cameraManager.targetFps = 2
            cameraManager.start()

            if (hasMicrophonePermission()) {
                setupVoiceCommands()
                voiceInputManager.onError = { message ->
                    runOnUiThread {
                        statusText.text = "语音不可用，可使用屏幕按钮"
                        Toast.makeText(this@MainActivity, message, Toast.LENGTH_LONG).show()
                    }
                }
                voiceConfigured = true
                // 只在应用可见时监听，避免退到后台后继续占用麦克风。
                if (activityVisible) voiceInputManager.startListening()
            } else {
                statusText.text = "麦克风未授权，请使用屏幕按钮"
            }
        }

        // 监听场景模式切换（仅响应显式切换，不响应初始发射）
        lifecycleScope.launch {
            var isFirstEmission = true
            sceneAnalyzer.modeFlow.collectLatest { mode ->
                modeText.text = mode.displayName
                updateModeButtonStates(mode)
                if (isFirstEmission) {
                    isFirstEmission = false
                    return@collectLatest  // 跳过 StateFlow 初始值，避免启动时多余播报
                }
                val announcement = when (mode) {
                    SceneMode.CROSSING -> "已切换到过马路模式。仅供辅助，请确认行人信号并结合盲杖、导盲犬和现场路况"
                    else -> "已切换到${mode.displayName}"
                }
                ttsManager.speakImmediately(announcement)
            }
        }
    }

    /**
     * 帧处理流水线：摄像头帧 → 场景分析 → TTS播报
     * 加入帧节流：每秒最多分析一次，避免每帧都触发播报。
     */
    private fun setupFramePipeline() {
        cameraManager.onFrameAvailable = frameCallback@{ bitmap ->
            val now = System.currentTimeMillis()
            if (!analysisGate.tryAcquire(now)) {
                bitmap.recycle()
                return@frameCallback
            }

            lifecycleScope.launch(Dispatchers.Default) {
                try {
                    val result = sceneAnalyzer.analyze(bitmap)
                    if (result.hasCloseObstacle) proximityVibrator.alert()
                    if (result.speechText.isNotBlank()) {
                        val priority = when (result.mode) {
                            SceneMode.CROSSING, SceneMode.PAYMENT -> TTSManager.SpeechPriority.HIGH
                            else -> if (result.hasCloseObstacle) TTSManager.SpeechPriority.HIGH
                                else TTSManager.SpeechPriority.NORMAL
                        }
                        withContext(Dispatchers.Main) {
                            speechText.text = result.speechText
                            statusText.text = "识别完成"
                            ttsManager.speak(result.speechText, priority)
                        }
                    }
                } catch (e: Exception) {
                    withContext(Dispatchers.Main) {
                        statusText.text = "识别失败"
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
            // 唤醒反馈：提示用户正在聆听
            ttsManager.speakImmediately("我在")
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
        cameraManager.toggleFlash(mode == SceneMode.PAYMENT)
        sceneAnalyzer.switchMode(mode)
    }

    private fun setupAccessibleControls() {
        modeButtons = mapOf(
            SceneMode.GENERAL to findViewById(R.id.btn_general),
            SceneMode.CROSSING to findViewById(R.id.btn_crossing),
            SceneMode.READING to findViewById(R.id.btn_reading),
            SceneMode.PAYMENT to findViewById(R.id.btn_payment),
            SceneMode.FINDING to findViewById(R.id.btn_finding)
        )
        modeButtons.forEach { (mode, button) ->
            button.setOnClickListener { switchMode(mode) }
        }
        findViewById<Button>(R.id.btn_repeat).setOnClickListener {
            if (!ttsManager.repeatLast()) ttsManager.speakImmediately("暂无可重复的播报")
        }
        updateModeButtonStates(SceneMode.GENERAL)
    }

    private fun updateModeButtonStates(currentMode: SceneMode) {
        modeButtons.forEach { (mode, button) ->
            val selected = mode == currentMode
            button.isSelected = selected
            ViewCompat.setStateDescription(button, if (selected) "当前模式" else null)
        }
    }

    override fun onStart() {
        super.onStart()
        activityVisible = true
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
