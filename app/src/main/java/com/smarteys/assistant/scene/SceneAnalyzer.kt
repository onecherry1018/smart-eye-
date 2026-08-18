package com.smarteys.assistant.scene

import android.content.Context
import android.graphics.Bitmap
import android.util.Log
import com.smarteys.assistant.inference.*
import com.smarteys.assistant.utils.ObjectSpatialAdvisor
import com.smarteys.assistant.utils.CurrencyOcrFusion
import kotlinx.coroutines.*
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow

/**
 * 场景分析器 —— 多模态感知融合核心。
 * 管理当前场景模式、协调各识别模块、融合多源结果并产出语音播报文本。
 */
class SceneAnalyzer(private val context: Context) {

    companion object {
        private const val TAG = "SceneAnalyzer"
    }

    data class SceneResult(
        val mode: SceneMode,
        val objects: List<ObjectDetector.Detection>,
        val textBlocks: List<OCREngine.TextBlock>,
        val trafficLight: TrafficLightDetector.TrafficLight?,
        val currencyResult: CurrencyRecognizer.CurrencyResult?,
        val speechText: String,
        val hasCloseObstacle: Boolean,
        val timestamp: Long = System.currentTimeMillis()
    )

    // 识别模块
    private val objectDetector = ObjectDetector(context)
    private val ocrEngine = OCREngine(context)
    private val trafficLightDetector = TrafficLightDetector(context)
    private val currencyRecognizer = CurrencyRecognizer(context)

    // 状态
    private var currentMode = SceneMode.GENERAL
    private val _modeFlow = MutableStateFlow(currentMode)
    val modeFlow: StateFlow<SceneMode> = _modeFlow

    private var lastAnnounceTime = 0L
    private var lastAnnouncedKey = ""
    private val automaticRepeatInterval = 8_000L

    /** COCO 英文标签仅用于模型内部；播报始终使用中文。 */
    private val speechLabels = mapOf(
        "person" to "人", "bicycle" to "自行车", "car" to "汽车", "motorcycle" to "摩托车",
        "airplane" to "飞机", "bus" to "公交车", "train" to "火车", "truck" to "卡车",
        "boat" to "船", "traffic light" to "红绿灯", "fire hydrant" to "消防栓",
        "stop sign" to "停车标志", "parking meter" to "停车计时器", "bench" to "长凳",
        "bird" to "鸟", "cat" to "猫", "dog" to "狗", "horse" to "马", "sheep" to "羊",
        "cow" to "牛", "elephant" to "大象", "bear" to "熊", "zebra" to "斑马",
        "giraffe" to "长颈鹿", "backpack" to "背包", "umbrella" to "雨伞",
        "handbag" to "手提包", "tie" to "领带", "suitcase" to "行李箱", "frisbee" to "飞盘",
        "skis" to "滑雪板", "snowboard" to "单板滑雪板", "sports ball" to "球", "kite" to "风筝",
        "baseball bat" to "棒球棒", "baseball glove" to "棒球手套", "skateboard" to "滑板",
        "surfboard" to "冲浪板", "tennis racket" to "网球拍", "bottle" to "瓶子",
        "wine glass" to "酒杯", "cup" to "杯子", "fork" to "叉子", "knife" to "刀",
        "spoon" to "勺子", "bowl" to "碗", "banana" to "香蕉", "apple" to "苹果",
        "sandwich" to "三明治", "orange" to "橙子", "broccoli" to "西兰花", "carrot" to "胡萝卜",
        "hot dog" to "热狗", "pizza" to "披萨", "donut" to "甜甜圈", "cake" to "蛋糕",
        "chair" to "椅子", "couch" to "沙发", "potted plant" to "盆栽", "bed" to "床",
        "dining table" to "餐桌", "toilet" to "马桶", "tv" to "电视", "laptop" to "笔记本电脑",
        "mouse" to "鼠标", "remote" to "遥控器", "keyboard" to "键盘", "cell phone" to "手机",
        "microwave" to "微波炉", "oven" to "烤箱", "toaster" to "烤面包机", "sink" to "水槽",
        "refrigerator" to "冰箱", "book" to "书", "clock" to "时钟", "vase" to "花瓶",
        "scissors" to "剪刀", "teddy bear" to "泰迪熊", "hair drier" to "吹风机", "toothbrush" to "牙刷"
    )

    private val scope = CoroutineScope(Dispatchers.Default + SupervisorJob())

    /** 初始化：加载所有模型 */
    suspend fun initialize(): Result<Unit> = withContext(Dispatchers.IO) {
        // 手机上的多个 ORT Session 同时建图会产生很高的瞬时内存占用，部分厂商
        // 驱动还会因此随机初始化失败。顺序加载只发生在启动阶段，可靠性更重要。
        val results = listOf(
            "通用物体识别" to objectDetector.load(),
            "文字识别" to ocrEngine.load(),
            "信号灯识别" to trafficLightDetector.load(),
            "货币识别" to currencyRecognizer.load()
        )

        val failures = results.mapNotNull { (name, result) ->
            result.exceptionOrNull()?.let { error ->
                Log.e(TAG, "$name 模型加载失败", error)
                name
            }
        }
        if (failures.isEmpty()) Result.success(Unit)
        else Result.failure(Exception("以下模块加载失败：${failures.joinToString("、")}"))
    }

    /**
     * 分析一帧图像，返回融合后的场景结果。
     * 根据当前模式决定激活哪些模块。
     */
    suspend fun analyze(bitmap: Bitmap): SceneResult = coroutineScope {
        val mode = currentMode
        val modules = mode.activeModules

        val objDeferred = if (SceneMode.Module.OBJECT_DETECTION in modules) {
            async { objectDetector.detect(bitmap) }
        } else null

        val ocrDeferred = if (SceneMode.Module.OCR in modules) {
            async { ocrEngine.recognize(bitmap) }
        } else null

        val tlDeferred = if (SceneMode.Module.TRAFFIC_LIGHT in modules) {
            async { trafficLightDetector.detect(bitmap) }
        } else null

        val curDeferred = if (SceneMode.Module.CURRENCY in modules) {
            async { currencyRecognizer.recognize(bitmap) }
        } else null

        val objects = objDeferred?.await() ?: emptyList()
        val textBlocks = ocrDeferred?.await() ?: emptyList()
        val trafficLight = tlDeferred?.await()
        val classifierCurrency = curDeferred?.await()
        val currency = if (mode == SceneMode.PAYMENT) {
            CurrencyOcrFusion.fuse(classifierCurrency, CurrencyOcrFusion.extract(textBlocks))
        } else {
            classifierCurrency
        }

        val positionedObjects = objects.map { ObjectSpatialAdvisor.position(it, bitmap.width, bitmap.height) }
        val speechText = buildSpeechText(mode, positionedObjects, textBlocks, trafficLight, currency)
        val hasCloseObstacle = positionedObjects.any { it.isTooClose }

        SceneResult(mode, objects, textBlocks, trafficLight, currency, speechText, hasCloseObstacle)
    }

    /** 切换场景模式 */
    fun switchMode(mode: SceneMode) {
        currentMode = mode
        _modeFlow.value = mode
    }

    fun getCurrentMode(): SceneMode = currentMode

    /** 构建语音播报文本 —— 关键信息优先，不同模式播报策略不同 */
    @Synchronized
    private fun buildSpeechText(
        mode: SceneMode,
        positionedObjects: List<ObjectSpatialAdvisor.PositionedObject>,
        textBlocks: List<OCREngine.TextBlock>,
        trafficLight: TrafficLightDetector.TrafficLight?,
        currency: CurrencyRecognizer.CurrencyResult?
    ): String {
        val parts = mutableListOf<String>()

        when (mode) {
            SceneMode.CROSSING -> {
                trafficLight?.let {
                    parts.add(trafficLightDetector.toSpeechText(it))
                }
            }
            SceneMode.READING -> {
                if (textBlocks.isNotEmpty()) {
                    parts.add(textBlocks.joinToString(" ") { it.text })
                }
            }
            SceneMode.PAYMENT -> {
                currency?.let {
                    parts.add(currencyRecognizer.toSpeechText(it))
                }
            }
            SceneMode.FINDING -> {
                val top = positionedObjects
                    .filter { it.detection.confidence >= 0.45f }
                    .sortedByDescending { it.detection.confidence }
                    .distinctBy { it.detection.label }
                    .take(3)
                if (top.isNotEmpty()) {
                    parts.add(top.joinToString("，") {
                        "${it.direction.speech}检测到${speechLabel(it.detection.label)}"
                    } + if (top.any { it.isTooClose }) "，距离较近，请注意" else "")
                }
            }
            SceneMode.GENERAL -> {
                // 通用模式优先物体；文字识别只在阅读模式启用，避免拖慢安全反馈。
                val top = positionedObjects
                    .filter { it.detection.confidence >= 0.45f }
                    .sortedByDescending { it.detection.confidence }
                    .distinctBy { it.detection.label }
                    .take(3)
                if (top.isNotEmpty()) {
                    parts.add(top.joinToString("，") {
                        "${it.direction.speech}检测到${speechLabel(it.detection.label)}"
                    } + if (top.any { it.isTooClose }) "，距离较近，请注意" else "")
                }
                if (textBlocks.isNotEmpty() && textBlocks.any { it.confidence > 0.7f }) {
                    val texts = textBlocks.filter { it.confidence > 0.7f }.take(3)
                    if (texts.isNotEmpty()) {
                        parts.add("文字：" + texts.joinToString(" ") { it.text })
                    }
                }
            }
        }

        val text = parts.joinToString("。")
        if (text.isBlank()) return ""

        val semanticKey = buildSemanticKey(mode, positionedObjects, textBlocks, trafficLight, currency)
        val now = System.currentTimeMillis()
        return if (shouldAnnounce(semanticKey, now)) text else ""
    }

    /** 相同语义在冷却期内不重复播报；新物体或新方位立即播报。 */
    private fun shouldAnnounce(semanticKey: String, now: Long): Boolean {
        if (semanticKey == lastAnnouncedKey && now - lastAnnounceTime < automaticRepeatInterval) {
            return false
        }

        lastAnnouncedKey = semanticKey
        lastAnnounceTime = now
        return true
    }

    /** 构建语义去重键：同类型物体集合相同时视为相同内容 */
    private fun buildSemanticKey(
        mode: SceneMode,
        positionedObjects: List<ObjectSpatialAdvisor.PositionedObject>,
        textBlocks: List<OCREngine.TextBlock>,
        trafficLight: TrafficLightDetector.TrafficLight?,
        currency: CurrencyRecognizer.CurrencyResult?
    ): String {
        return when (mode) {
            SceneMode.CROSSING -> trafficLight?.let { "crossing_${it.state.name}" } ?: ""
            SceneMode.READING -> textBlocks.take(3).joinToString("|") { it.text }
            SceneMode.PAYMENT -> currency?.let { "payment_${it.value}" } ?: ""
            SceneMode.FINDING -> positionedObjects.filter { it.detection.confidence >= 0.45f }
                .sortedByDescending { it.detection.confidence }.distinctBy { it.detection.label }.take(5)
                .joinToString("|") { "${it.direction.name}:${it.detection.label}:${it.isTooClose}" }
            SceneMode.GENERAL -> {
                val objKey = positionedObjects.filter { it.detection.confidence >= 0.45f }
                    .sortedByDescending { it.detection.confidence }.distinctBy { it.detection.label }.take(5)
                    .joinToString("|") { "${it.direction.name}:${it.detection.label}:${it.isTooClose}" }
                val textKey = textBlocks.filter { it.confidence > 0.7f }
                    .take(3).joinToString("|") { it.text }
                "$objKey||$textKey"
            }
        }
    }

    private fun speechLabel(label: String): String = speechLabels[label] ?: label

    fun release() {
        scope.cancel()
        objectDetector.release()
        ocrEngine.release()
        trafficLightDetector.release()
        currencyRecognizer.release()
    }
}
