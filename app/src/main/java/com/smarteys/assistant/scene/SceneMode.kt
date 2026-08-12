package com.smarteys.assistant.scene

/**
 * 场景模式定义与切换逻辑。
 * 不同模式下激活不同的识别模型组合，优化功耗与播报策略。
 */
enum class SceneMode(
    val displayName: String,
    val voiceCommand: String,          // 语音切换指令
    val activeModules: Set<Module>,     // 此模式下激活的识别模块
    val announceIntervalMs: Long,       // 播报间隔（毫秒）
    val description: String
) {
    GENERAL(
        displayName = "通用模式",
        voiceCommand = "通用模式",
        // OCR is intentionally kept in the explicit reading mode. Running it on
        // every general-mode frame delays safety-critical object feedback.
        activeModules = setOf(Module.OBJECT_DETECTION),
        announceIntervalMs = 3000L,
        description = "实时检测周围物体和障碍物"
    ),
    CROSSING(
        displayName = "过马路模式",
        voiceCommand = "过马路",
        activeModules = setOf(Module.TRAFFIC_LIGHT),
        announceIntervalMs = 0L,     // 状态变化即时播报
        description = "检测交通信号灯状态"
    ),
    READING(
        displayName = "阅读模式",
        voiceCommand = "读一读",
        activeModules = setOf(Module.OCR),
        announceIntervalMs = 0L,     // 一次性朗读全文
        description = "朗读摄像头前的文字内容"
    ),
    PAYMENT(
        displayName = "付款模式",
        voiceCommand = "看钱",
        activeModules = setOf(Module.CURRENCY, Module.OCR),
        announceIntervalMs = 0L,     // 识别后播报
        description = "识别货币面额"
    ),
    FINDING(
        displayName = "找东西模式",
        voiceCommand = "找",
        activeModules = setOf(Module.OBJECT_DETECTION),
        announceIntervalMs = 2000L,
        description = "寻找特定物品"
    );

    enum class Module {
        OBJECT_DETECTION,
        OCR,
        TRAFFIC_LIGHT,
        CURRENCY
    }

    companion object {
        /** 根据语音指令匹配模式 */
        fun fromVoiceCommand(command: String): SceneMode? {
            val normalized = command.trim()
            return entries.firstOrNull { mode ->
                normalized.contains(mode.voiceCommand)
            }
        }
    }
}
