---
AIGC:
    Label: "1"
    ContentProducer: 001191440300708461136T1XGW3
    ProduceID: 6aeb5d1ca524086bde4a1ab5fec9540c_3cdefde584d711f192ac525400e6dd8f
    ReservedCode1: r8z2HdfGkzVtHqOUtZEZjxHCwDWqgln1SBsFUyfSgxndOvuTdeJaOUct/fD+wy+WsuSRWNpfp+57gIEmaih5HAna9XlUDWjZ2nHpE0znBTSLN01PnkVLbEwHKjoJaxq7EWOMjRKGFFfu0Dn7tKlAcztj5NLuRfJ0oCuA5XdihOdgEYbXKCVDTTr5w1M=
    ContentPropagator: 001191440300708461136T1XGW3
    PropagateID: 6aeb5d1ca524086bde4a1ab5fec9540c_3cdefde584d711f192ac525400e6dd8f
    ReservedCode2: r8z2HdfGkzVtHqOUtZEZjxHCwDWqgln1SBsFUyfSgxndOvuTdeJaOUct/fD+wy+WsuSRWNpfp+57gIEmaih5HAna9XlUDWjZ2nHpE0znBTSLN01PnkVLbEwHKjoJaxq7EWOMjRKGFFfu0Dn7tKlAcztj5NLuRfJ0oCuA5XdihOdgEYbXKCVDTTr5w1M=
---

# SmartEye 视障辅助系统 - 完整模块架构

## 一、总体目标
为视障人士提供"拍摄 → 识别 → 语音播报"的端侧辅助，覆盖四类场景：
1. 交通信号灯状态检测
2. 货币面额识别
3. 文字信息读取（OCR）
4. 通用物体检测（障碍物/桌椅/电梯按钮等）

## 二、Android 端架构

### 2.1 模块划分

```
MainActivity（主控 / 用户交互）
  ├─ CameraManager ────── CameraX 持续取帧
  ├─ ModuleRouter ──────── 根据用户选择/触发，调度检测模块
  ├─ TrafficLightDetector ─ YOLOv8n ONNX（信号灯 + 红/黄/绿）
  ├─ CurrencyRecognizer ── MobileNetV3-Small ONNX（6 类面额）
  ├─ ObjectDetector ────── YOLOv8n COCO ONNX（80 类通用物体）
  ├─ OCREngine ────────── PaddleOCR ONNX（文字检测 + 识别）
  └─ TTSManager ────────── Android TextToSpeech
```

### 2.2 数据流

```
CameraX (预览流) 
   → 分帧（每 N 帧取 1 帧，避免持续高负载）
   → 缩放到模型输入尺寸
   → 送入对应模块（单次只跑一个模块）
   → 后处理得到结果
   → TTSManager 播报
```

### 2.3 触发策略
- **手动切换**：用户按不同按钮选择"看路" / "看钱" / "读字"
- **自动轮询**：长按一个按钮自动每 2 秒识别一次
- **全部静音** / **取消静音**

## 三、模型方案详细设计

### 3.1 交通信号灯（已在训练）

| 项 | 值 |
|---|---|
| 架构 | YOLOv8n |
| 数据集 | LISA Traffic Light（17400 张） |
| 类别 | 红 / 黄 / 绿（多分类，预训练模型自动分类） |
| 训练参数 | 50 epoch, batch=8, imgsz=640 |
| 状态 | 已集成，待独立场景评测 |
| 输出 | `app/src/main/assets/models/traffic_light_yolo_nano.onnx` |

### 3.2 货币面额（已训练）

| 项 | 值 |
|---|---|
| 架构 | MobileNetV3-Small（分类） |
| 数据集 | RMB-Dataset（6 类真实纸币共 787 张） |
| 类别 | 1元 / 5元 / 10元 / 20元 / 50元 / 100元 |
| 训练参数 | 30 epoch, batch=16, imgsz=224 |
| 输出 | `app/src/main/assets/models/currency_mobilenet_v4.onnx` |
| 独立测试 | 124 张，准确率 99.19%；10 元 Recall 95.83% |

### 3.3 通用物体检测（已集成，待评测）

| 项 | 值 |
|---|---|
| 架构 | YOLOv8n / YOLO11n（COCO 预训练） |
| 数据集 | COCO 2017（80 类） |
| 类别 | person, car, chair, dining table, door, sink, refrigerator, bottle, cup, traffic light, stop sign, fire hydrant 等 |
| 模型来源 | 直接从 ultralytics 下载预训练权重 |
| 导出命令 | `yolo export model=yolov8n.pt format=onnx imgsz=640` |
| 输出 | `app/src/main/assets/models/object_yolov8n.onnx` |
| 标签 | `app/src/main/assets/labels/coco_labels.txt` |

### 3.4 OCR 文字识别（已集成，待评测）

| 项 | 值 |
|---|---|
| 方案 | PaddleOCR Mobile / ONNX 导出 |
| 模型组成 | 检测 (DB) + 方向分类 + 识别 (CRNN) |
| 替代方案 | Tesseract 4 Android 绑定（轻量但中文差） |
| 推荐 | PaddleOCR v4 移动端 + 量化 |
| 输出 | `app/src/main/assets/models/ocr_det.onnx` + `ocr_rec.onnx` + `dict.txt` |
| 语言 | 默认中文（`dict.txt` 包含 6000+ 简体字符） |

## 四、模型管理工具

### 4.1 ModelAssets
- 解决 ONNX Runtime 无法从 assets 直接读取
- 首次启动时把模型 / 标签 / 字典 复制到 `context.filesDir`
- 所有推理模块通过 `ModelAssets.getModelPath(name)` 统一获取

```java
public class ModelAssets {
    public static String getModelPath(Context ctx, String name);
    public static String getLabelFilePath(Context ctx, String name);
    private static void copyIfNotExists(Context ctx, String assetPath, String destPath);
}
```

### 4.2 模型清单
```java
public class ModelRegistry {
    public static final String TRAFFIC_LIGHT = "traffic_light_yolo_nano.onnx";
    public static final String CURRENCY = "currency_mobilenet_v4.onnx";
    public static final String OBJECT = "object_yolov8n.onnx";
    public static final String OCR_DET = "ch_PP-OCRv4_det.onnx";
    public static final String OCR_REC = "ch_PP-OCRv4_rec.onnx";
}
```

## 五、用户交互设计

### 5.1 主界面
- 大按钮 4 个，分别对应"信号灯 / 货币 / 文字 / 通用物体"
- 顶部当前模式显示
- 底部"语音播报"开关
- 长按按钮 = 进入持续识别模式

### 5.2 语音播报
- 使用 Android `TextToSpeech` + `Locale.CHINESE`
- 中文可用性必须检查（status==SUCCESS 不等价）
- 失败时给 Toast 提示
- 优先级：信号灯 > OCR > 物体 > 货币（同帧只播报最重要的）

## 六、数据准备 / 训练

### 6.1 数据集汇总
| 数据集 | 来源 | 用途 |
|---|---|---|
| LISA Traffic Light | Kaggle | 信号灯 |
| RMB-Dataset | GitHub | 货币 |
| COCO 2017 | ultralytics | 通用物体 |
| 中文合成 OCR 数据 | PaddleOCR 官方 | 文字识别 |

### 6.2 训练脚本汇总
| 脚本 | 输出 |
|---|---|
| `scripts/train_lisa_subset.py` | 信号灯 ONNX |
| `scripts/train_currency.py` | 货币 ONNX |
| `scripts/export_object_yolov8n.py` | 直接导出预训练 ONNX |
| `scripts/export_ocr_onnx.py` | 导出 PaddleOCR ONNX |
| `scripts/export_models.py` | 一键导出全部 ONNX |

## 七、当前进度

| 模块 | 状态 |
|---|---|
| 项目骨架（Android） | ✅ 已有 |
| 信号灯识别 | ✅ 已集成，待独立评测 |
| 货币训练数据 | ✅ 就绪 |
| 货币训练与独立评测 | ✅ 99.19%（124 张测试集） |
| 通用物体 | ✅ 已集成，待黄金样本 |
| OCR | ✅ 已集成，待黄金样本 |
| ModelAssets 工具 | ✅ 已实现并校验资源缺失 |

## 八、优先级路线

1. 为信号灯、通用物体和 OCR 补充带标注黄金样本
2. 扩充货币的陌生纸币、背景负样本和拒识数据
3. 在准确率门槛下继续尝试量化或 FP16
4. 处理原生依赖的 16 KB page-size 兼容警告
5. 最后执行真机性能、稳定性和无障碍测试
*（内容由AI生成，仅供参考）*
