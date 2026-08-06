---
AIGC:
    Label: "1"
    ContentProducer: 001191440300708461136T1XGW3
    ProduceID: 6aeb5d1ca524086bde4a1ab5fec9540c_1ee1ef157e8111f1baf4525400bff409
    ReservedCode1: XRreKlf/e7piwsuCOscp79fPa3w9tCsFx77WnXU1x1//pkvCciPcZ6JbsiBV4/cpnEB5NnofEC9AT30U6vyy17jS/OB2TsI1PN2WVhY1AajLr4tSd/t1lNYcsNIoCNw7x/VCKOKPAQXly3PioljTvnIRa0+XGQQBF1g9BowhvIrpaPXcOQNzI5GtWfA=
    ContentPropagator: 001191440300708461136T1XGW3
    PropagateID: 6aeb5d1ca524086bde4a1ab5fec9540c_1ee1ef157e8111f1baf4525400bff409
    ReservedCode2: XRreKlf/e7piwsuCOscp79fPa3w9tCsFx77WnXU1x1//pkvCciPcZ6JbsiBV4/cpnEB5NnofEC9AT30U6vyy17jS/OB2TsI1PN2WVhY1AajLr4tSd/t1lNYcsNIoCNw7x/VCKOKPAQXly3PioljTvnIRa0+XGQQBF1g9BowhvIrpaPXcOQNzI5GtWfA=
---

# SmartEye —— 视障人士智能助手

> "用耳朵看见世界" —— 面向 1700 万视障人群的多模态感知辅助应用

## 快速开始

### 环境要求

- Android Studio Hedgehog (2023.1.1) 或更高
- Android SDK 34
- Kotlin 1.9.20
- JDK 17
- 测试设备：Android 8.0+ (API 26+)，推荐骁龙 7 Gen2 以上

### 1. 克隆与导入

```bash
git clone <repo-url>
cd SmartEye
```

用 Android Studio 打开项目根目录，等待 Gradle Sync 完成。

### 2. 下载模型

```bash
# 修改 scripts/download_models.sh 中的下载地址后执行
bash scripts/download_models.sh
```

模型需手动导出并放置到 `app/src/main/assets/models/`：

| 模型 | 用途 | 导出方式 |
|------|------|----------|
| object_yolov8n.onnx | 通用物体检测 | YOLOv8n COCO，FP32 |
| traffic_light_yolo_nano.onnx | 红/绿/黄信号灯检测 | YOLO，FP32 |
| currency_mobilenet_v4.onnx | 人民币六分类 | MobileNetV3-Small，FP32 |
| ch_PP-OCRv4_det.onnx | 文字检测 | PaddleOCR DB，FP32 |
| ch_ppocr_mobile_v2.0_cls.onnx | 文字方向分类 | PaddleOCR，FP32 |
| ch_PP-OCRv4_rec.onnx | 中文文字识别 | PaddleOCR，FP32 |

### 3. 构建与运行

```bash
./gradlew assembleDebug
adb install app/build/outputs/apk/debug/app-debug.apk
```

### 4. 语音指令

| 指令 | 功能 |
|------|------|
| "小智同学" | 唤醒（热词） |
| "通用模式" | 物体检测 + OCR |
| "过马路" | 信号灯检测 |
| "读一读" | OCR 朗读 |
| "看钱" | 货币识别 |
| "找xxx" | 寻找物品 |
| "帮助" | 指令列表 |

### 5. 手势操作

| 手势 | 功能 |
|------|------|
| 双击屏幕 | 切换简洁/详细模式 |
| 长按屏幕 | 重复最近播报 |

## 项目结构

```
SmartEye/
├── app/
│   ├── src/main/
│   │   ├── java/com/smarteys/assistant/
│   │   │   ├── MainActivity.kt               # 主界面 + 手势交互
│   │   │   ├── camera/
│   │   │   │   └── CameraManager.kt           # CameraX 相机管理
│   │   │   ├── inference/
│   │   │   │   ├── InferenceEngine.kt         # ONNX Runtime 推理引擎
│   │   │   │   ├── ObjectDetector.kt          # 物体检测器
│   │   │   │   ├── OCREngine.kt               # OCR 识别引擎
│   │   │   │   ├── TrafficLightDetector.kt    # 信号灯检测器
│   │   │   │   └── CurrencyRecognizer.kt      # 货币识别器
│   │   │   ├── scene/
│   │   │   │   ├── SceneMode.kt               # 场景模式定义
│   │   │   │   └── SceneAnalyzer.kt           # 多模态感知融合
│   │   │   ├── voice/
│   │   │   │   ├── VoiceInputManager.kt       # 语音输入
│   │   │   │   ├── TTSManager.kt              # 语音播报
│   │   │   │   └── VoiceInputService.kt       # 前台服务
│   │   │   └── utils/
│   │   │       ├── DeviceInfo.kt              # 设备算力分级
│   │   │       └── ResultFusion.kt            # 结果融合
│   │   ├── res/
│   │   │   ├── layout/activity_main.xml
│   │   │   └── values/
│   │   └── assets/models/      # ← 模型文件存放处
│   └── build.gradle.kts
├── scripts/
│   └── download_models.sh
├── build.gradle.kts
└── settings.gradle.kts
```

## 技术栈

| 层级 | 技术 |
|------|------|
| 语言 | Kotlin |
| UI | CameraX + ConstraintLayout |
| 推理引擎 | ONNX Runtime Mobile (AAR) |
| 模型格式 | ONNX FP32（INT8 仅在通过回归门槛后采用） |
| 语音唤醒 | Porcupine（离线） |
| 语音识别 | Vosk（离线） |
| TTS | Android 系统 TTS |
| 异步 | Kotlin Coroutines + Flow |

## 当前工程基线

| 指标 | 当前状态 |
|------|------|
| 分析频率 | 最多约 1 FPS，且同一时间只运行一帧推理 |
| 货币独立测试 | 99.19%（固定 124 张测试集；仍需补充真实场景数据） |
| Debug APK | 约 131 MB；离线 Vosk 模型是主要占用 |
| 真机延迟/内存 | 尚未测量 |

## License

## 本地回归测试

货币、物体、交通灯和 OCR 都有离线 ONNX 回归入口：

```powershell
python scripts/test_currency_golden.py
python scripts/generate_perception_fixtures.py
python scripts/test_perception_golden.py
```

`tests/golden/source` 保存人工检查过的母图，`generated` 保存固定变体。生成样本只用于防止预处理、标签映射和模型接入发生回退，不能代替真机真实场景准确率测试。

Apache 2.0
*（内容由AI生成，仅供参考）*
