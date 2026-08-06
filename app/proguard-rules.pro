# SmartEye ProGuard Rules

# ---- ONNX Runtime ----
-keep class ai.onnxruntime.** { *; }
-dontwarn ai.onnxruntime.**

# ---- Vosk offline speech recognition ----
-keep class org.vosk.** { *; }
-keep class com.alphacephei.** { *; }
-dontwarn org.vosk.**

# ---- Kotlin Coroutines ----
-keepnames class kotlinx.coroutines.internal.MainDispatcherFactory {}
-keepnames class kotlinx.coroutines.CoroutineExceptionHandler {}

# ---- CameraX ----
-keep class androidx.camera.** { *; }
-dontwarn androidx.camera.**

# ---- Keep model files ----
-keepclassmembers class * {
    @android.webkit.JavascriptInterface <methods>;
}

# ---- Prevent R8 from stripping native libs ----
-keep class com.smarteys.assistant.** { *; }
