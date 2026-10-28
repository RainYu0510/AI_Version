import os
import numpy as np
import cv2
import matplotlib.pyplot as plt


# 輔助函式 : 對調 BGR -> RGB
def to_rgb(img):
    if img.ndim == 3:
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return img


def rotate_bad(img, angle):
    # 錯誤示範：輸出大小維持原圖大小，四個角會被裁掉
    nr, nc = img.shape[:2]
    M = cv2.getRotationMatrix2D(((nc - 1) / 2, (nr - 1) / 2), angle, 1.0)
    return cv2.warpAffine(img, M, (nc, nr))


def rotate_no_crop(img, angle):
    # 正確作法：放大畫布，旋轉後不會被裁切
    nr, nc = img.shape[:2]
    cx, cy = (nc - 1) / 2, (nr - 1) / 2      # 像素座標是 0 ~ nc-1，中心在 (nc-1)/2

    # 1. 以影像中心為旋轉中心，取得 2x3 旋轉矩陣（angle > 0 為逆時針）
    M = cv2.getRotationMatrix2D((cx, cy), angle, 1.0)

    # 2. 計算旋轉後外接矩形的大小
    #    new_w = w|cos| + h|sin| ， new_h = w|sin| + h|cos|
    cos, sin = abs(M[0, 0]), abs(M[0, 1])
    new_w = int(round(nc * cos + nr * sin))
    new_h = int(round(nc * sin + nr * cos))

    # 3. 平移：把旋轉中心移到新畫布的中心
    M[0, 2] += (new_w - 1) / 2 - cx
    M[1, 2] += (new_h - 1) / 2 - cy

    # 4. 進行仿射轉換（雙線性內插，空白處補黑色）
    return cv2.warpAffine(img, M, (new_w, new_h), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=0)


# 主程式
def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))

    # 讀取影像
    while True:
        path = input("請輸入影像檔名或路徑（例如 milkfrog.jpg）：").strip().strip('"')
        if not os.path.isabs(path):
            path = os.path.join(base_dir, path)
        img = cv2.imread(path, cv2.IMREAD_COLOR) if os.path.isfile(path) else None
        if img is not None:
            break
        print("  找不到影像或無法讀取，請重新輸入。")

    nr, nc = img.shape[:2]
    print(f"影像大小：{nr} x {nc}")

    # 輸入任意角度
    while True:
        s = input("請輸入旋轉角度（度，正值為逆時針，例如 90）[預設 90]：").strip()
        if s == "":
            angle = 90.0
            break
        try:
            angle = float(s)
            break
        except ValueError:
            print("  輸入不正確，請重新輸入。")

    good = rotate_no_crop(img, angle)
    bad = rotate_bad(img, angle)
    print(f"旋轉後大小：{good.shape[0]} x {good.shape[1]}")

    # 儲存結果
    out_dir = os.path.join(base_dir, "results")
    os.makedirs(out_dir, exist_ok=True)
    name = os.path.splitext(os.path.basename(path))[0]
    tag = f"{angle:g}".replace("-", "m").replace(".", "p")
    cv2.imwrite(os.path.join(out_dir, f"{name}_rotate{tag}_good.png"), good)
    cv2.imwrite(os.path.join(out_dir, f"{name}_rotate{tag}_bad.png"), bad)

    # 顯示比較圖
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for ax, im in zip(axes, [img, good, bad]):
        ax.imshow(to_rgb(im))
        ax.axis("off")
    plt.tight_layout()
    # 存檔的比較圖不加文字
    plt.savefig(os.path.join(out_dir, f"{name}_rotate{tag}_summary.png"), dpi=120)
    print(f"結果已存到：{out_dir}")

    # 視窗顯示時才加上標題
    titles = ["Original", f"Good ({angle:g} deg)", f"Bad ({angle:g} deg)"]
    for ax, title in zip(axes, titles):
        ax.set_title(title)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
