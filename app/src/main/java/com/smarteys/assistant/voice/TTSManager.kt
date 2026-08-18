package com.smarteys.assistant.voice

import android.content.Context
import android.os.Handler
import android.os.Looper
import android.speech.tts.TextToSpeech
import android.speech.tts.UtteranceProgressListener
import android.widget.Toast
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch
import kotlinx.coroutines.cancel
import java.util.Locale
import java.util.UUID
import java.util.ArrayDeque
import kotlin.coroutines.resume
import kotlin.coroutines.suspendCoroutine

/**
 * Android TTS 的单通道播报管理器。
 * 自动场景播报最多保留一条待播内容，避免每一帧都创建协程、在播报结束后集中爆发。
 */
class TTSManager(private val context: Context) {

    enum class SpeechPriority { HIGH, NORMAL, LOW }

    private var tts: TextToSpeech? = null
    private var isInitialized = false
    private var initializing = false
    private var isSpeaking = false
    private var activeUtteranceId: String? = null
    private val completionCallbacks = mutableMapOf<String, () -> Unit>()
    private var pendingNormalText: String? = null
    private val pendingImportantTexts = ArrayDeque<String>()
    private var lastSpeakTime = 0L
    private var lastAcceptedText = ""
    private var lastAcceptedTime = 0L
    private var lastRepeatableText: String? = null

    private val minSpeakInterval = 3_500L
    private val duplicateInterval = 8_000L
    private val mainHandler = Handler(Looper.getMainLooper())
    private val scope = CoroutineScope(Dispatchers.Main + SupervisorJob())

    data class SpeechConfig(
        val speechRate: Float = 1.0f,
        val pitch: Float = 1.0f,
        val useSimplifiedMode: Boolean = false
    )

    var config = SpeechConfig()
        private set

    suspend fun initialize(): Result<Unit> = suspendCoroutine { cont ->
        if (isInitialized) {
            cont.resume(Result.success(Unit))
            return@suspendCoroutine
        }

        if (initializing) {
            scope.launch {
                while (initializing) delay(50)
                cont.resume(
                    if (isInitialized) Result.success(Unit)
                    else Result.failure(Exception("TTS 初始化失败"))
                )
            }
            return@suspendCoroutine
        }

        initializing = true
        tts = TextToSpeech(context, TextToSpeech.OnInitListener { status ->
            if (status != TextToSpeech.SUCCESS) {
                initializing = false
                cont.resume(Result.failure(Exception("TTS 初始化失败: $status")))
                return@OnInitListener
            }

            val localeChain = listOf(
                Locale.SIMPLIFIED_CHINESE,
                Locale.CHINESE,
                Locale.TRADITIONAL_CHINESE,
                Locale.ENGLISH
            )
            val chosen = localeChain.firstOrNull { locale ->
                val result = tts?.setLanguage(locale) ?: TextToSpeech.LANG_NOT_SUPPORTED
                result != TextToSpeech.LANG_MISSING_DATA && result != TextToSpeech.LANG_NOT_SUPPORTED
            }
            if (chosen == null) {
                initializing = false
                cont.resume(Result.failure(Exception("无法加载中文语音数据，请在系统设置中下载中文语音包")))
                return@OnInitListener
            }

            tts?.apply {
                setSpeechRate(config.speechRate)
                setPitch(config.pitch)
                setOnUtteranceProgressListener(object : UtteranceProgressListener() {
                    override fun onStart(utteranceId: String?) = Unit

                    override fun onDone(utteranceId: String?) {
                        finishUtterance(utteranceId)
                    }

                    @Deprecated("Deprecated in Java")
                    override fun onError(utteranceId: String?) {
                        finishUtterance(utteranceId)
                    }
                })
            }
            isInitialized = true
            initializing = false
            cont.resume(Result.success(Unit))
        })
    }

    /**
     * 请求场景播报。NORMAL 只保存最新一条待播内容，不堆积队列；LOW 在忙时直接丢弃。
     */
    fun speak(text: String, priority: SpeechPriority = SpeechPriority.NORMAL) {
        if (!isInitialized || text.isBlank()) return

        val now = System.currentTimeMillis()
        if (text == lastAcceptedText && now - lastAcceptedTime < duplicateInterval) return
        lastRepeatableText = text

        when (priority) {
            SpeechPriority.HIGH -> {
                pendingNormalText = null
                lastAcceptedText = text
                lastAcceptedTime = now
                enqueueCompleteUtterance(text)
            }

            SpeechPriority.NORMAL -> {
                lastAcceptedText = text
                lastAcceptedTime = now
                if (isSpeaking) {
                    // 新的场景结果覆盖旧的待播结果，绝不累积。
                    pendingNormalText = text
                } else {
                    // SceneAnalyzer already rate-limits semantic repeats. Dropping a
                    // fresh result here made the first object announcement disappear.
                    doSpeak(text)
                }
            }

            SpeechPriority.LOW -> {
                if (!isSpeaking && now - lastSpeakTime >= minSpeakInterval) {
                    lastAcceptedText = text
                    lastAcceptedTime = now
                    doSpeak(text)
                }
            }
        }
    }

    /** 用于明确的用户交互反馈；等待当前完整句结束，不截断语音。 */
    fun speakImmediately(text: String) {
        if (!isInitialized) {
            Toast.makeText(context, "语音播报未就绪，请检查中文语音包是否已安装", Toast.LENGTH_SHORT).show()
            return
        }
        if (text.isBlank()) return
        pendingNormalText = null
        enqueueCompleteUtterance(text)
    }

    /** 明确表达“当前句完成后播报”的调用入口。 */
    fun speakAfterCurrent(text: String) = speakImmediately(text)

    /**
     * 播放唤醒应答，并在声音真正结束后通知录音模块开始接收指令。
     * 这可以避免扬声器的“我在，请说”被 Vosk 当作用户指令。
     */
    fun speakWakePrompt(text: String, onDone: () -> Unit) {
        if (!isInitialized || text.isBlank()) {
            onDone()
            return
        }
        pendingNormalText = null
        pendingImportantTexts.clear()
        if (isSpeaking) {
            activeUtteranceId = null
            tts?.stop()
            isSpeaking = false
        }
        doSpeak(text, onDone)
    }

    /** 唤醒词触发时立即静音，清除尚未播放的内容，但保留“重复播报”的历史。 */
    fun pauseForVoiceCommand() {
        pendingNormalText = null
        pendingImportantTexts.clear()
        activeUtteranceId = null
        tts?.stop()
        isSpeaking = false
    }

    /** 重复最近一次场景识别播报；交互提示本身不会覆盖该内容。 */
    fun repeatLast(): Boolean {
        val text = lastRepeatableText ?: return false
        speakImmediately(text)
        return true
    }

    private fun enqueueCompleteUtterance(text: String) {
        if (!isSpeaking) {
            doSpeak(text)
            return
        }
        // Important interaction feedback is ordered and never replaces another
        // important sentence. This guarantees sentence boundaries are respected.
        if (pendingImportantTexts.lastOrNull() != text) pendingImportantTexts.addLast(text)
    }

    private fun doSpeak(text: String, onDone: (() -> Unit)? = null) {
        val utteranceId = UUID.randomUUID().toString()
        if (onDone != null) completionCallbacks[utteranceId] = onDone
        activeUtteranceId = utteranceId
        isSpeaking = true // 不等 onStart，防止短时间内多个调用绕过节流。
        lastSpeakTime = System.currentTimeMillis()
        val result = tts?.speak(text, TextToSpeech.QUEUE_FLUSH, null, utteranceId)
        if (result == TextToSpeech.ERROR) {
            activeUtteranceId = null
            isSpeaking = false
            completionCallbacks.remove(utteranceId)?.invoke()
        }
    }

    private fun finishUtterance(utteranceId: String?) {
        mainHandler.post {
            if (utteranceId == null || utteranceId != activeUtteranceId) return@post
            activeUtteranceId = null
            isSpeaking = false
            completionCallbacks.remove(utteranceId)?.invoke()
            val next = if (pendingImportantTexts.isNotEmpty()) {
                pendingImportantTexts.removeFirst()
            } else {
                pendingNormalText.also { pendingNormalText = null }
            }
            if (next != null && isInitialized) doSpeak(next)
        }
    }

    fun stop() {
        pendingNormalText = null
        pendingImportantTexts.clear()
        activeUtteranceId = null
        tts?.stop()
        isSpeaking = false
    }

    fun updateConfig(newConfig: SpeechConfig) {
        config = newConfig
        tts?.apply {
            setSpeechRate(config.speechRate)
            setPitch(config.pitch)
        }
    }

    fun toggleMode(): Boolean {
        config = config.copy(useSimplifiedMode = !config.useSimplifiedMode)
        return config.useSimplifiedMode
    }

    fun isActive(): Boolean = isSpeaking

    fun release() {
        pendingNormalText = null
        pendingImportantTexts.clear()
        activeUtteranceId = null
        completionCallbacks.clear()
        scope.cancel()
        tts?.stop()
        tts?.shutdown()
        tts = null
        isSpeaking = false
        isInitialized = false
        lastRepeatableText = null
    }
}
