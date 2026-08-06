package com.smarteys.assistant.inference

import ai.onnxruntime.*
import android.content.Context
import com.smarteys.assistant.utils.DeviceInfo
import java.nio.FloatBuffer
import java.util.EnumSet

/**
 * ONNX Runtime 推理引擎封装。
 * 负责模型加载、INT8 量化推理、硬件加速选择。
 */
class InferenceEngine private constructor(
    private val env: OrtEnvironment,
    private val session: OrtSession
) {
    data class Config(
        val modelPath: String,
        val useGPU: Boolean = false,
        val useNPU: Boolean = false,
        val numThreads: Int = DeviceInfo.getRecommendedThreads(),
        val intraOpNumThreads: Int = numThreads,
        val optimizationLevel: GraphOptimizationLevel = GraphOptimizationLevel.ENABLE_ALL
    )

    enum class GraphOptimizationLevel { DISABLE_ALL, BASIC, EXTENDED, ENABLE_ALL }

    companion object {
        private var ortEnv: OrtEnvironment? = null

        fun getEnv(): OrtEnvironment {
            return ortEnv ?: OrtEnvironment.getEnvironment().also { ortEnv = it }
        }

        fun create(context: Context, config: Config): InferenceEngine {
            val env = getEnv()

            val sessionOptions = OrtSession.SessionOptions().apply {
                if (config.useNPU) {
                    addNnapi()  // Android NNAPI for NPU acceleration
                }
                if (config.useGPU) {
                    // ONNX Runtime will attempt GPU via OpenCL on Android
                }
                setOptimizationLevel(when (config.optimizationLevel) {
                    GraphOptimizationLevel.DISABLE_ALL -> OrtSession.SessionOptions.OptLevel.NO_OPT
                    GraphOptimizationLevel.BASIC -> OrtSession.SessionOptions.OptLevel.BASIC_OPT
                    GraphOptimizationLevel.EXTENDED -> OrtSession.SessionOptions.OptLevel.EXTENDED_OPT
                    GraphOptimizationLevel.ENABLE_ALL -> OrtSession.SessionOptions.OptLevel.ALL_OPT
                })
                setIntraOpNumThreads(config.intraOpNumThreads)
            }

            val session = env.createSession(config.modelPath, sessionOptions)
            return InferenceEngine(env, session)
        }
    }

    /**
     * 运行推理。输入多通道 Float 数组（CHW 格式），返回输出张量 Map。
     */
    fun run(inputs: Map<String, OnnxTensor>): Result<OrtSession.Result> {
        return runCatching {
            session.run(inputs)
        }
    }

    /**
     * 创建 CHW 格式的 Float 输入张量。
     * @param name 输入节点名
     * @param data CHW flat array
     * @param shape longArrayOf(1, channels, height, width)  NCHW
     */
    fun createFloatTensor(name: String, data: FloatArray, shape: LongArray): OnnxTensor {
        return OnnxTensor.createTensor(env, java.nio.FloatBuffer.wrap(data), shape)
    }

    /** 获取输入节点信息 */
    fun getInputInfo(): Map<String, NodeInfo> = session.inputInfo

    /** 获取输出节点信息 */
    fun getOutputInfo(): Map<String, NodeInfo> = session.outputInfo

    fun close() {
        session.close()
    }
}
