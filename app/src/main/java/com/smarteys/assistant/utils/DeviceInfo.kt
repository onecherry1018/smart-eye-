package com.smarteys.assistant.utils

import android.os.Build
import android.content.Context
import android.app.ActivityManager

/**
 * 设备信息检测与算力分级工具。
 * 根据 SoC 型号、RAM 大小等自动判断设备档位，
 * 供推理引擎选择对应精度的模型。
 */
object DeviceInfo {

    enum class Tier {
        HIGH,    // 骁龙8系列 / 天玑9000+ / 麒麟9000+
        MID,     // 骁龙7系列 / 天玑8000 / 麒麟8000
        LOW      // 入门级芯片 / RAM < 6GB
    }

    private var cachedTier: Tier? = null

    fun getTier(context: Context): Tier {
        cachedTier?.let { return it }

        val tier = detectTier(context)
        cachedTier = tier
        return tier
    }

    private fun detectTier(context: Context): Tier {
        val hardware = Build.HARDWARE.lowercase()
        val board = Build.BOARD.lowercase()
        val socInfo = "$hardware $board ${Build.SUPPORTED_ABIS.joinToString()}"

        val totalRamGB = getTotalRamGB(context)

        // 高端判定：旗舰SoC 且 RAM >= 8GB
        val highSoc = listOf(
            "sm8450", "sm8475", "sm8550", "sm8650",  // 骁龙8系列
            "taro", "kalama", "pineapple",
            "dimensity 9000", "dimensity 9200", "dimensity 9300",
            "kirin 9000", "kirin 9010", "kirin 9020",
            "tensor g3", "tensor g4"
        )
        if (highSoc.any { socInfo.contains(it) } && totalRamGB >= 8) {
            return Tier.HIGH
        }

        // 低端判定：RAM < 6GB 或 低端SoC
        val lowSoc = listOf(
            "sm4250", "sm4350", "sm4450",  // 骁龙4系列
            "mt6765", "mt6768", "mt6769",   // 联发科G系列入门
            "sc9863", "unisoc"
        )
        if (totalRamGB < 6 || lowSoc.any { socInfo.contains(it) }) {
            return Tier.LOW
        }

        return Tier.MID
    }

    private fun getTotalRamGB(context: Context): Float {
        val am = context.getSystemService(Context.ACTIVITY_SERVICE) as ActivityManager
        val mi = android.os.Build.VERSION.SDK_INT >= 23
        val memInfo = ActivityManager.MemoryInfo()
        am.getMemoryInfo(memInfo)
        return memInfo.totalMem / (1024f * 1024f * 1024f)
    }

    /** 是否支持 NPU 加速（简化判断） */
    fun hasNPU(): Boolean {
        return Build.HARDWARE.lowercase().let {
            it.contains("kirin") ||       // 华为麒麟NPU
            it.contains("dimensity") ||   // 天玑APU
            it.contains("sm8") ||         // 骁龙8系列Hexagon
            it.contains("tensor")         // Google Tensor TPU
        }
    }

    /** 获取推荐的推理线程数 */
    fun getRecommendedThreads(): Int {
        return maxOf(2, Runtime.getRuntime().availableProcessors() / 2)
    }
}
