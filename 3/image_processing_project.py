import os
# 組合路徑 (os.path.join)、判斷檔案是否存在 (os.path.isfile)、建立資料夾 (os.makedirs) 
import numpy as np
import cv2
import matplotlib.pyplot as plt

# 讓 matplotlib 可以顯示中文標題（Windows 內建字型）
plt.rcParams["font.sans-serif"] = ["Microsoft JhengHei", "Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

# 三個函式直接從同資料夾的課本檔案匯入，不重複定義
from image_formation_model import image_formation_model
from image_downsampling import image_downsampling
from image_quantization import image_quantization

# 輔助函式 : 對調 BGR -> RGB
def to_rgb(img):
    if img.ndim == 3:
        if img.shape[2] == 4:
            img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return img


def ask(prompt, cast, default, valid):
    # 讀取使用者輸入。直接按 Enter 使用預設值，輸入錯誤會重問。
    while True:
        s = input(f"{prompt} [預設 {default}]：").strip()
        if s == "":
            return default
        try:
            v = cast(s)
            if valid(v):
                return v
        except ValueError:
            pass
        print("  輸入不正確，請重新輸入。")

# 主程式
def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))

    # 讀取影像
    while True:
        path = input("請輸入影像檔名或路徑（例如 milkfrog.jpg）：").strip().strip('"')
        if not os.path.isabs(path):
            path = os.path.join(base_dir, path)
        img = cv2.imread(path, cv2.IMREAD_UNCHANGED) if os.path.isfile(path) else None
        if img is not None:
            break
        print("  找不到影像或無法讀取，請重新輸入。")
    if img.ndim == 3 and img.shape[2] == 4:          # 去掉透明通道
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)

    nr, nc = img.shape[:2]
    print(f"影像大小：{nr} x {nc}，{'彩色' if img.ndim == 3 else '灰階'}")

    # 輸入參數
    sigma = ask("打光半徑 sigma（> 0）", float, 400.0, lambda v: v > 0)
    x0 = ask(f"光源中心列座標 x0（0 ~ {nr - 1}）", int, nr // 2, lambda v: 0 <= v < nr)
    y0 = ask(f"光源中心行座標 y0（0 ~ {nc - 1}）", int, nc // 2, lambda v: 0 <= v < nc)
    rate = ask(f"取樣率（1 ~ {min(nr, nc)} 的整數）", int, 2, lambda v: 1 <= v <= min(nr, nc))
    bits = ask("量化位元數（1 ~ 8）", int, 3, lambda v: 1 <= v <= 8)

    # 依序處理：打光 → 取樣 → 量化
    # 1. 打光：課本函式只處理三通道，灰階圖先轉成三通道，處理完再取回一個通道
    if img.ndim == 2:
        img_light = image_formation_model(cv2.cvtColor(img, cv2.COLOR_GRAY2BGR), x0, y0, sigma)[:, :, 0]
    else:
        img_light = image_formation_model(img, x0, y0, sigma)

    # 2. 取樣：課本函式只處理單通道，彩色圖逐通道取樣後再合併
    if img_light.ndim == 3:
        img_down = np.dstack([image_downsampling(img_light[:, :, k], rate) for k in range(3)])
    else:
        img_down = image_downsampling(img_light, rate)

    # 3. 量化：課本函式灰階與彩色都能直接用
    img_quant = image_quantization(img_down, bits)

    # 儲存影像
    out_dir = os.path.join(base_dir, "results")
    os.makedirs(out_dir, exist_ok=True)
    name = os.path.splitext(os.path.basename(path))[0]
    outputs = {
        f"{name}_1_lighting_sigma{sigma:g}.png": img_light,
        f"{name}_2_downsampling_x{rate}.png": img_down,
        f"{name}_3_quantization_{bits}bits.png": img_quant,
    }
    for fname, im in outputs.items():
        cv2.imwrite(os.path.join(out_dir, fname), im)

    # 以 matplotlib 顯示
    level_text = f"每通道 {2 ** bits} 階" if img.ndim == 3 else f"{2 ** bits} 個灰階"
    items = [
        (img, f"原始影像\n{nr}x{nc}"),
        (img_light, f"打光 sigma={sigma:g}\n中心=({x0},{y0})"),
        (img_down, f"取樣 1/{rate}\n{img_down.shape[0]}x{img_down.shape[1]}"),
        (img_quant, f"量化 {bits} bits\n{level_text}"),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.8))
    for ax, (im, title) in zip(axes, items):
        # nearest 內插讓取樣後的像素格子清楚可見；灰階固定 0~255 避免自動拉伸對比
        ax.imshow(to_rgb(im), cmap="gray", vmin=0, vmax=255, interpolation="nearest")
        ax.set_title(title)
        ax.axis("off")
    fig.tight_layout()
    summary_path = os.path.join(out_dir, f"{name}_summary.png")
    fig.savefig(summary_path, dpi=150)

    print("\n已儲存到", out_dir)
    for fname in list(outputs) + [os.path.basename(summary_path)]:
        print("  ", fname)
    plt.show()


if __name__ == "__main__":
    main()
