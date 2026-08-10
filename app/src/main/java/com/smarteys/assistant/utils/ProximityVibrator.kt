package com.smarteys.assistant.utils

import android.content.Context
import android.os.Build
import android.os.VibrationEffect
import android.os.Vibrator
import android.os.VibratorManager

/** Rate-limited vibration used for close-obstacle warnings. */
class ProximityVibrator(context: Context) {
    private val vibrator: Vibrator = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
        context.getSystemService(VibratorManager::class.java).defaultVibrator
    } else {
        @Suppress("DEPRECATION")
        context.getSystemService(Context.VIBRATOR_SERVICE) as Vibrator
    }
    private var lastAlertAt = 0L

    fun alert(nowMs: Long = System.currentTimeMillis()) {
        if (!vibrator.hasVibrator() || nowMs - lastAlertAt < ALERT_COOLDOWN_MS) return
        lastAlertAt = nowMs
        val effect = VibrationEffect.createWaveform(longArrayOf(0, 160, 90, 240), -1)
        vibrator.vibrate(effect)
    }

    companion object {
        private const val ALERT_COOLDOWN_MS = 2_500L
    }
}
