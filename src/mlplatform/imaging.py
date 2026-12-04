"""图片处理：多格式统一转码（不拉伸）。

``normalize_image``：jpg/png/webp/bmp/tif/gif/ppm…… 全部转成同一种格式（默认 jpg），
自动 EXIF 转正、透明底铺白、CMYK/16bit/调色板统一成 RGB。
可选的 ``max_side`` 是**等比缩放**（绝不拉伸变形）。

平台从不改变图片的原始分辨率：训练/推理时的缩放与补边（letterbox）由框架
（ultralytics / torchvision）自己完成，这里只负责"格式统一"。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PIL import Image, ImageOps

__all__ = [
    "IMAGE_EXTS",
    "OPENABLE_EXTS",
    "normalize_image",
    "image_size",
]

IMAGE_EXTS = {
    ".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff", ".gif", ".jfif", ".ppm", ".pgm",
}
OPENABLE_EXTS = IMAGE_EXTS

# 统一转码的目标后缀
FORMAT_EXT = {"jpg": ".jpg", "jpeg": ".jpg", "png": ".png", "webp": ".webp"}
FORMAT_PIL = {"jpg": "JPEG", "jpeg": "JPEG", "png": "PNG", "webp": "WEBP"}


# --------------------------------------------------------------------------- #
# 统一转码
# --------------------------------------------------------------------------- #
def normalize_image(
    src: str | Path,
    dst: str | Path,
    fmt: str = "jpg",
    quality: int = 95,
    max_side: int = 0,
) -> dict[str, Any]:
    """把任意格式图片转成统一格式；返回尺寸等元信息。"""
    if hasattr(src, "read"):
        dst = Path(dst)          # 内存中的图片（上传场景）
    else:
        src, dst = Path(src), Path(dst)
    fmt = fmt.lower()
    if fmt not in FORMAT_PIL:
        raise ValueError(f"不支持的图片格式: {fmt}（可选 jpg/png/webp）")
    dst.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(src) as im:
        try:
            im.seek(0)  # 动图只取第一帧
        except (EOFError, ValueError):
            pass
        im = ImageOps.exif_transpose(im)
        orig_w, orig_h = im.size
        if im.mode in ("RGBA", "LA", "P"):
            im = im.convert("RGBA")
            background = Image.new("RGB", im.size, (255, 255, 255))
            background.paste(im, mask=im.split()[-1])
            im = background
        elif im.mode not in ("RGB", "L"):
            im = im.convert("RGB")
        elif im.mode == "L":
            im = im.convert("RGB")

        scale = 1.0
        if max_side and max(im.size) > max_side:
            scale = max_side / float(max(im.size))
            new_size = (max(1, round(im.width * scale)), max(1, round(im.height * scale)))
            im = im.resize(new_size, Image.LANCZOS)

        fmt_pil = FORMAT_PIL[fmt]
        save_kw: dict[str, Any] = {}
        if fmt_pil == "JPEG":
            save_kw = {"quality": int(quality), "subsampling": 0, "optimize": True}
        elif fmt_pil == "PNG":
            save_kw = {"optimize": True}
        else:
            save_kw = {"quality": int(quality), "method": 4}
        im.save(dst, format=fmt_pil, **save_kw)
        width, height = im.size
    return {
        "width": int(width),
        "height": int(height),
        "orig_width": int(orig_w),
        "orig_height": int(orig_h),
        "scale": round(scale, 6),
        "format": fmt,
        "bytes": dst.stat().st_size,
    }


def image_size(path: str | Path) -> tuple[int, int]:
    with Image.open(path) as im:
        return im.width, im.height
