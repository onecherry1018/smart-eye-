package com.smarteys.assistant.voice

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.Service
import android.content.Intent
import android.os.Binder
import android.os.IBinder
import androidx.core.app.NotificationCompat
import com.smarteys.assistant.R

/**
 * 前台服务 —— 保持语音监听在后台持续运行。
 * 当应用切到后台时，通过通知告知用户语音助手仍在工作。
 */
class VoiceInputService : Service() {

    private val binder = LocalBinder()
    private var voiceInputManager: VoiceInputManager? = null

    inner class LocalBinder : Binder() {
        fun getService(): VoiceInputService = this@VoiceInputService
    }

    override fun onBind(intent: Intent?): IBinder = binder

    override fun onCreate() {
        super.onCreate()
        createNotificationChannel()
    }

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        val notification = buildNotification()
        startForeground(NOTIFICATION_ID, notification)

        voiceInputManager = VoiceInputManager(this)
        voiceInputManager?.startListening()

        return START_STICKY
    }

    fun getVoiceInputManager(): VoiceInputManager? = voiceInputManager

    override fun onDestroy() {
        voiceInputManager?.stopListening()
        voiceInputManager = null
        super.onDestroy()
    }

    private fun createNotificationChannel() {
        val channel = NotificationChannel(
            CHANNEL_ID,
            "语音助手",
            NotificationManager.IMPORTANCE_LOW
        ).apply {
            description = "语音助手正在后台监听"
        }
        val manager = getSystemService(NotificationManager::class.java)
        manager.createNotificationChannel(channel)
    }

    private fun buildNotification(): Notification {
        return NotificationCompat.Builder(this, CHANNEL_ID)
            .setContentTitle("小智同学")
            .setContentText("语音助手正在运行，说\'小智同学\'唤醒我")
            .setSmallIcon(android.R.drawable.ic_btn_speak_now)
            .setOngoing(true)
            .setPriority(NotificationCompat.PRIORITY_LOW)
            .build()
    }

    companion object {
        private const val CHANNEL_ID = "smart_eye_voice_service"
        private const val NOTIFICATION_ID = 1001
    }
}
