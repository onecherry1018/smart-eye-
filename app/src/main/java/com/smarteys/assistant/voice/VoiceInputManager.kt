package com.smarteys.assistant.voice

import android.content.Context
import android.media.AudioFormat
import android.media.AudioRecord
import android.media.MediaRecorder
import android.util.Log
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.suspendCancellableCoroutine
import org.json.JSONObject
import org.json.JSONArray
import org.vosk.Model
import org.vosk.Recognizer
import org.vosk.android.StorageService
import java.io.IOException

/**
 * 基于 Vosk 的离线语音输入：监听唤醒词，并在唤醒后识别一条指令。
 */
class VoiceInputManager(private val context: Context) {

    companion object {
        private const val TAG = "VoiceInputManager"
        private const val MODEL_ASSET_PATH = "vosk-model-small-cn-0.22"
        private const val MODEL_STORAGE_DIR = "vosk-model"
        private const val COMMAND_TIMEOUT_SEC = 5
        private const val SILENCE_TIMEOUT_SEC = 0.8f
        private const val CHUNK_MS = 200
    }

    enum class State {
        IDLE,
        LISTENING,
        WAKED,
        RECOGNIZING,
        ERROR
    }

    data class VoiceCommand(
        val rawText: String,
        val intent: Intent,
        val confidence: Float
    )

    enum class Intent {
        MODE_GENERAL,
        MODE_CROSSING,
        MODE_READING,
        MODE_PAYMENT,
        MODE_FINDING,
        FIND_OBJECT,
        REPEAT,
        DESCRIBE,
        HELP,
        UNKNOWN
    }

    private val _state = MutableStateFlow(State.IDLE)
    val state: StateFlow<State> = _state

    private var model: Model? = null
    private var recognizer: Recognizer? = null
    private var audioRecord: AudioRecord? = null
    private var scope = newScope()
    /** Vosk 和 AudioRecord 都含原生句柄，读取、识别与释放绝不能并发。 */
    private val nativeResourceLock = Any()
    @Volatile private var isRunning = false

    private var wakeTime = 0L
    private var lastSpeechTime = 0L
    @Volatile private var commandCaptureEnabled = false
    private val collectedText = StringBuilder()
    private var pendingPartialText = ""

    private val sampleRate = 16_000
    private val chunkSamples = sampleRate * CHUNK_MS / 1_000
    private val bufferSize = maxOf(
        AudioRecord.getMinBufferSize(
            sampleRate,
            AudioFormat.CHANNEL_IN_MONO,
            AudioFormat.ENCODING_PCM_16BIT
        ),
        chunkSamples * 2
    )

    // Vosk 对“智/志/知”和“同学/同鞋”的混淆很常见，离线唤醒需要覆盖这些稳定误识别。
    private val wakePhrases = setOf(
        "小智同学", "小智同學", "小志同学", "小志同學",
        "小知同学", "小知同學", "小智同鞋", "小志同鞋", "小知同鞋"
    )

    /** 限定语法可显著减少中文小模型在重新打开后受环境播报干扰产生的漂移。 */
    private val wakeGrammar = JSONArray(
        listOf(
            "小智 同学", "小志 同学", "小知 同学",
            "小智 同鞋", "小志 同鞋", "小知 同鞋", "[unk]"
        )
    ).toString()

    private val commandKeywords = listOf(
        listOf("通用模式", "通用", "普通模式", "日常模式") to Intent.MODE_GENERAL,
        listOf("过马路模式", "过马路", "过街模式", "红绿灯模式", "红绿灯") to Intent.MODE_CROSSING,
        listOf("阅读模式", "读一读", "读文字", "念一下") to Intent.MODE_READING,
        listOf("付款模式", "支付模式", "看钱", "识别钱", "识别纸币") to Intent.MODE_PAYMENT,
        listOf("找东西模式", "寻找模式", "找东西") to Intent.MODE_FINDING,
        listOf("再说一遍", "重复一遍", "重复播报") to Intent.REPEAT,
        listOf("详细描述", "详细模式") to Intent.DESCRIBE,
        listOf("帮助", "有什么功能", "指令列表") to Intent.HELP,
        listOf("找", "寻找") to Intent.FIND_OBJECT
    )

    private val commandGrammar = JSONArray(
        commandKeywords.flatMap { it.first }.flatMap { phrase ->
            // 同时提供连续词和逐字空格形式，兼容 Vosk 中文词典的不同切分。
            listOf(phrase, phrase.toCharArray().joinToString(" "))
        }.distinct() + "[unk]"
    ).toString()

    var onWakeWordDetected: (() -> Unit)? = null
    var onCommandRecognized: ((VoiceCommand) -> Unit)? = null
    var onCommandSessionFinished: (() -> Unit)? = null
    var onError: ((String) -> Unit)? = null

    /** 初始化模型并开始监听。StorageService 的参数顺序为 assets 路径、存储目录。 */
    fun startListening() {
        if (isRunning) return
        if (!scope.coroutineContext.isActive) {
            scope = newScope()
        }
        isRunning = true

        scope.launch {
            try {
                val loadedModel = unpackModel()
                synchronized(nativeResourceLock) {
                    // 模型解压期间 Activity 可能已经进入后台；此时不能再创建原生句柄。
                    if (!isRunning || !isActive) {
                        loadedModel.close()
                        return@synchronized
                    }
                    model = loadedModel
                    recognizer = Recognizer(loadedModel, sampleRate.toFloat()).apply {
                        setWords(true)
                        setPartialWords(true)
                        setGrammar(wakeGrammar)
                    }

                    audioRecord = AudioRecord(
                        // 比普通 MIC 更适合语音识别，并尽量减少扬声器回声被当作指令的概率。
                        MediaRecorder.AudioSource.VOICE_RECOGNITION,
                        sampleRate,
                        AudioFormat.CHANNEL_IN_MONO,
                        AudioFormat.ENCODING_PCM_16BIT,
                        bufferSize
                    )
                    check(audioRecord?.state == AudioRecord.STATE_INITIALIZED) {
                        "AudioRecord 初始化失败"
                    }

                    audioRecord?.startRecording()
                    _state.value = State.LISTENING
                }
                if (!isRunning || !isActive) return@launch
                Log.i(TAG, "Vosk model loaded; wake-word listening started")

                val buffer = ShortArray(chunkSamples)
                while (isActive && isRunning) {
                    synchronized(nativeResourceLock) {
                        if (!isRunning) return@synchronized
                        val readSize = audioRecord?.read(buffer, 0, buffer.size) ?: -1
                        if (readSize > 0 && isRunning) {
                            processAudioChunk(
                                if (readSize == buffer.size) buffer else buffer.copyOf(readSize)
                            )
                        }
                    }
                }
            } catch (_: CancellationException) {
                // onStop 的正常生命周期取消，不应被报告成语音模块故障。
            } catch (e: SecurityException) {
                fail("麦克风权限被拒绝", e)
            } catch (e: Exception) {
                fail("语音模块启动失败", e)
            }
        }
    }

    private suspend fun unpackModel(): Model = suspendCancellableCoroutine { continuation ->
        StorageService.unpack(
            context,
            MODEL_ASSET_PATH,
            MODEL_STORAGE_DIR,
            object : StorageService.Callback<Model> {
                override fun onComplete(result: Model?) {
                    if (!continuation.isActive) {
                        result?.close()
                    } else if (result != null) {
                        continuation.resumeWith(Result.success(result))
                    } else {
                        continuation.resumeWith(Result.failure(IOException("Vosk 模型加载结果为空")))
                    }
                }
            },
            object : StorageService.Callback<IOException> {
                override fun onComplete(result: IOException?) {
                    if (continuation.isActive) {
                        continuation.resumeWith(
                            Result.failure(result ?: IOException("Vosk 模型解压失败"))
                        )
                    }
                }
            }
        )
    }

    private fun processAudioChunk(audioData: ShortArray) {
        val rec = recognizer ?: return
        // Every active state checks for the wake phrase. Saying it again always
        // abandons the old/incomplete command and starts a fresh command window.
        if (_state.value == State.LISTENING) processWakeWord(rec, audioData)
        else if (_state.value == State.WAKED || _state.value == State.RECOGNIZING) {
            processCommand(rec, audioData)
        }
    }

    private fun processWakeWord(rec: Recognizer, audioData: ShortArray) {
        val hasFinalResult = rec.acceptWaveForm(audioData, audioData.size)
        val partialText = resultText(rec.partialResult, "partial")
        if (containsWakeWord(partialText)) {
            Log.i(TAG, "Wake word detected in partial result: $partialText")
            onWakeDetected()
            return // 状态已切换，不能再用同一块音频的最终结果重复唤醒。
        }

        if (hasFinalResult) {
            val finalText = resultText(rec.result, "text")
            if (containsWakeWord(finalText)) {
                Log.i(TAG, "Wake word detected in final result: $finalText")
                onWakeDetected()
            }
        }
    }

    private fun processCommand(rec: Recognizer, audioData: ShortArray) {
        // 唤醒应答播放期间丢弃麦克风数据，防止识别到扬声器回声。
        if (!commandCaptureEnabled) return
        val now = System.currentTimeMillis()
        val hasFinalResult = rec.acceptWaveForm(audioData, audioData.size)

        if (hasFinalResult) {
            val finalText = resultText(rec.result, "text")
            if (containsWakeWord(finalText)) {
                Log.i(TAG, "Wake word restarted command in final result: $finalText")
                onWakeDetected(forceRestart = true)
                return
            }
            if (finalText.isNotBlank()) {
                appendFinalText(finalText)
                pendingPartialText = ""
                lastSpeechTime = now
                _state.value = State.RECOGNIZING
            }
        } else {
            val partialText = resultText(rec.partialResult, "partial")
            if (containsWakeWord(partialText)) {
                Log.i(TAG, "Wake word restarted command in partial result: $partialText")
                onWakeDetected(forceRestart = true)
                return
            }
            if (partialText.isNotBlank() && partialText != pendingPartialText) {
                pendingPartialText = partialText
                lastSpeechTime = now
                _state.value = State.RECOGNIZING
                // 模式词在 partial result 中已经完整出现时立即执行，无需再等待静音结束。
                val partialCommand = parseCommand(partialText)
                if (partialCommand.intent != Intent.UNKNOWN && partialCommand.intent != Intent.FIND_OBJECT) {
                    Log.i(TAG, "Command recognized early: $partialText")
                    onCommandRecognized?.invoke(partialCommand)
                    resetAfterCommand()
                    return
                }
            }
        }

        val hasCommandText = collectedText.isNotEmpty() || pendingPartialText.isNotBlank()
        val silentFor = (now - lastSpeechTime) / 1_000f
        val timedOut = (now - wakeTime) / 1_000f >= COMMAND_TIMEOUT_SEC
        if (hasCommandText && (silentFor >= SILENCE_TIMEOUT_SEC || timedOut)) {
            finishCommand(rec)
        } else if (timedOut) {
            Log.i(TAG, "Command timeout without speech")
            resetAfterCommand()
        }
    }

    private fun finishCommand(rec: Recognizer) {
        val finalTail = resultText(rec.finalResult, "text")
        val text = (collectedText.toString() + finalTail).trim().ifBlank { pendingPartialText.trim() }
        if (text.isNotBlank()) {
            Log.i(TAG, "Command recognized: $text")
            handleCommand(text)
        }
        resetAfterCommand()
    }

    private fun appendFinalText(text: String) {
        if (collectedText.isNotEmpty()) collectedText.append(' ')
        collectedText.append(text)
    }

    private fun onWakeDetected(forceRestart: Boolean = false) {
        if (!forceRestart && _state.value != State.LISTENING) return

        // 清除包含唤醒词的识别上下文，避免把“小智同学”再当成一条未知指令。
        recognizer?.reset()
        recognizer?.setGrammar(commandGrammar)
        _state.value = State.WAKED
        commandCaptureEnabled = false
        wakeTime = System.currentTimeMillis()
        lastSpeechTime = wakeTime
        collectedText.clear()
        pendingPartialText = ""
        onWakeWordDetected?.invoke()
    }

    /** TTS 唤醒应答播放完毕后，清空回声上下文并正式打开指令窗口。 */
    fun beginCommandRecognition() {
        synchronized(nativeResourceLock) {
            if (!isRunning || _state.value != State.WAKED) return
            recognizer?.reset()
            recognizer?.setGrammar(commandGrammar)
            collectedText.clear()
            pendingPartialText = ""
            wakeTime = System.currentTimeMillis()
            lastSpeechTime = wakeTime
            commandCaptureEnabled = true
        }
        Log.i(TAG, "Wake prompt finished; command listening started")
    }

    private fun resetAfterCommand() {
        collectedText.clear()
        pendingPartialText = ""
        commandCaptureEnabled = false
        recognizer?.reset()
        recognizer?.setGrammar(wakeGrammar)
        _state.value = State.LISTENING
        onCommandSessionFinished?.invoke()
    }

    private fun containsWakeWord(text: String): Boolean {
        val normalized = normalizeText(text)
        return wakePhrases.any { normalized.contains(it) }
    }

    private fun resultText(json: String, key: String): String = runCatching {
        JSONObject(json).optString(key, "").trim()
    }.getOrDefault("")

    private fun normalizeText(text: String): String = text.filter { it.isLetterOrDigit() }

    private fun handleCommand(rawText: String) {
        onCommandRecognized?.invoke(parseCommand(rawText))
    }

    fun parseCommand(rawText: String): VoiceCommand {
        val normalized = normalizeText(rawText)
        for ((keywords, intent) in commandKeywords) {
            if (keywords.any { normalized.contains(it) }) {
                return VoiceCommand(rawText.trim(), intent, 0.95f)
            }
        }
        return VoiceCommand(rawText.trim(), Intent.UNKNOWN, 0f)
    }

    private fun fail(message: String, error: Throwable) {
        Log.e(TAG, message, error)
        isRunning = false
        _state.value = State.ERROR
        onError?.invoke(message)
    }

    fun stopListening() {
        isRunning = false
        commandCaptureEnabled = false
        scope.cancel()
        synchronized(nativeResourceLock) {
            audioRecord?.let { record ->
                runCatching { record.stop() }
                record.release()
            }
            audioRecord = null
            recognizer?.close()
            recognizer = null
            model?.close()
            model = null
        }
        _state.value = State.IDLE
    }

    private fun newScope() = CoroutineScope(Dispatchers.IO + SupervisorJob())
}
