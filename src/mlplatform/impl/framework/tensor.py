"""张量式框架的公共预处理：实现层只做**框架不做的那一步**。

背景
----
平台里的模型实现分三类，预处理责任完全一样：

======================  ==========================================  ======================
类别                    例子                                        谁做归一化 / 缩放
======================  ==========================================  ======================
传"图片路径"给框架      ultralytics（YOLO / RT-DETR / SAM / FastSAM） 框架内部（LetterBox）
走线上 HTTP 接口        vlm-remote（OpenAI 兼容）                     自己（等比缩到 max_side）
**自己接张量**          torchvision-detect                             **框架内部**（见下）
======================  ==========================================  ======================

自己接张量的框架（torchvision 的 `GeneralizedRCNN` 系、ONNX/TensorRT engine、
MMDetection 等）通常**自带预处理**：torchvision 的 `model.transform`
（`GeneralizedRCNNTransform`）负责归一化 + 按 `min_size/max_size` 或 `fixed_size`
缩放，并在 eval 时用 `transform.postprocess` 把框还原到**原图像素坐标**。

所以实现层只应做框架不做的那一步：``0-255 -> 0-1`` 加上 "HWC -> CHW"（即
``ToTensor``）。**再做归一化或缩放就会和框架内部叠加**——实测 torchvision 上
喂进卷积的均值会偏到 −3 / −6 倍，同一张 COCO 图从 4 个框退化成 0 个框。

约定（`docs/IMPL.md` 第 4 节有同一份，改这里请同步）
----------------------------------------------------
1. 归一化、缩放、补边 → 框架内部；
2. 框坐标还原到原图 → 框架内部（``transform.postprocess`` / ``scale_boxes``）；
3. 平台的 ``imgsz`` → 接到框架入口（如 ``model.transform.min_size/max_size``），
   不要自己 ``Resize``；
4. 实现层只有 ``to_model_input()`` 这一个函数碰像素。

``tests/test_impl.py::test_impls_never_hand_roll_preprocessing`` 会扫描
``impl/`` 下所有文件，出现 ``Normalize(`` / ``Resize(`` / ``cv2.resize`` 即失败。
"""

from __future__ import annotations

from typing import Any

__all__ = ["to_model_input"]


def to_model_input(image: Any, device: str = "cpu") -> Any:
    """PIL 图 -> 模型可直接吃的张量（``1×3×H×W``，值域 ``[0,1]``）。

    只做两件框架不做的事：值域 ``0-255 -> 0-1`` 和 ``HWC -> CHW``。
    **不要**在这里加 Normalize / Resize——那两件事归框架内部
    （见模块 docstring）。

    Args:
        image: ``PIL.Image``（RGB）。
        device: ``"cpu"`` / ``"cuda:0"`` 等 torch 认识的写法。

    Returns:
        ``torch.Tensor``，形状 ``(1, 3, H, W)``，保持原图分辨率。
    """
    from torchvision import transforms

    return transforms.ToTensor()(image).to(device).unsqueeze(0)
