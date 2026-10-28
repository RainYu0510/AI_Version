import os
import numpy as np
import cv2
import matplotlib.pyplot as plt


# 輔助函式 : 對調 BGR -> RGB
def to_rgb(img):
    if img.ndim == 3:
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return img


def read_image(prompt, base_dir):
    # 反覆詢問直到讀到影像為止
    while True:
        path = input(prompt).strip().strip('"')
        if not os.path.isabs(path):
            path = os.path.join(base_dir, path)
        img = cv2.imread(path, cv2.IMREAD_COLOR) if os.path.isfile(path) else None
        if img is not None:
            return img, path
        print("  找不到影像或無法讀取，請重新輸入。")


def order_corners(pts):
    # 把任意順序的四個點排成：左上、右上、右下、左下
    pts = np.asarray(pts, dtype=np.float32)
    s = pts.sum(axis=1)            # x + y：左上最小、右下最大
    d = pts[:, 0] - pts[:, 1]      # x - y：右上最大、左下最小
    return np.float32([pts[np.argmin(s)], pts[np.argmax(d)],
                       pts[np.argmax(s)], pts[np.argmin(d)]])


def pick_corners(img, max_side=1000):
    # 用滑鼠在藝廊影像上點選畫框的四個角
    #   左鍵：加點    右鍵 / r：重設    Enter / 空白鍵：確認    Esc：離開
    scale = min(1.0, max_side / max(img.shape[:2]))     # 大圖縮小顯示
    disp = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    pts = []
    win = "Click 4 corners (Enter=OK, r=reset, Esc=quit)"

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and len(pts) < 4:
            pts.append((x / scale, y / scale))       # 換回原圖座標
        elif event == cv2.EVENT_RBUTTONDOWN:
            pts.clear()

    cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(win, on_mouse)
    while True:
        canvas = disp.copy()
        p = [(int(round(x * scale)), int(round(y * scale))) for x, y in pts]
        for i, q in enumerate(p):
            cv2.circle(canvas, q, 5, (0, 0, 255), -1)
            cv2.putText(canvas, str(i + 1), (q[0] + 6, q[1] - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        if len(p) >= 2:
            cv2.polylines(canvas, [np.int32(p)], len(p) == 4, (0, 255, 0), 2)
        cv2.imshow(win, canvas)

        key = cv2.waitKey(20) & 0xFF
        if key in (13, 32) and len(pts) == 4:
            break
        if key == ord("r"):
            pts.clear()
        if key == 27 or cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
            cv2.destroyAllWindows()
            raise SystemExit("已取消。")
    cv2.destroyAllWindows()
    return order_corners(pts)


def replace_painting(gallery, art, dst):
    # 透視轉換的逆過程：把「正面」的矩形影像投影回藝廊中歪斜的四邊形
    h, w = art.shape[:2]
    H_img, W_img = gallery.shape[:2]

    # 1. 來源四角（數位影像的矩形）→ 目的四角（畫框在藝廊中的位置）
    src = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
    H = cv2.getPerspectiveTransform(src, dst)

    # 2. 透視投影：warpPerspective 內部對每個輸出像素用 H^-1 反求來源位置，
    #    再做雙線性內插（反向映射，不會產生空洞）
    warped = cv2.warpPerspective(art, H, (W_img, H_img), flags=cv2.INTER_LINEAR,
                                 borderMode=cv2.BORDER_CONSTANT, borderValue=0)

    # 3. 用同一個 H 投影一張全白遮罩，得到四邊形區域（邊緣帶有內插的柔邊）
    mask = cv2.warpPerspective(np.full((h, w), 255, np.uint8), H, (W_img, H_img),
                               flags=cv2.INTER_LINEAR)
    alpha = (mask.astype(np.float32) / 255.0)[..., None]

    # 4. 合成：四邊形內用新畫作，外面保留原藝廊
    out = warped * alpha + gallery * (1.0 - alpha)
    return np.clip(out + 0.5, 0, 255).astype(np.uint8), H


# 主程式
def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))

    gallery, g_path = read_image("請輸入藝廊影像檔名或路徑（例如 gallery.jpg）：", base_dir)
    art, a_path = read_image("請輸入要置入的數位影像（例如 milkfrog.jpg）：", base_dir)
    print(f"藝廊影像大小：{gallery.shape[0]} x {gallery.shape[1]}")
    print(f"置入影像大小：{art.shape[0]} x {art.shape[1]}")

    # 點選畫框四角（順序不限，程式會自動排序）
    print("請在視窗中依序點選要取代之畫作的四個角，完成後按 Enter。")
    dst = pick_corners(gallery)
    print("畫框四角（左上、右上、右下、左下）：")
    for name, (x, y) in zip(["左上", "右上", "右下", "左下"], dst):
        print(f"  {name}: ({x:.1f}, {y:.1f})")

    result, H = replace_painting(gallery, art, dst)
    np.set_printoptions(precision=4, suppress=True)
    print("透視轉換矩陣 H：")
    print(H)

    # 儲存結果
    out_dir = os.path.join(base_dir, "results")
    os.makedirs(out_dir, exist_ok=True)
    g_name = os.path.splitext(os.path.basename(g_path))[0]
    a_name = os.path.splitext(os.path.basename(a_path))[0]
    cv2.imwrite(os.path.join(out_dir, f"{g_name}_with_{a_name}.png"), result)

    # 標出選取區域的藝廊原圖
    marked = gallery.copy()
    cv2.polylines(marked, [np.int32(np.round(dst))], True, (0, 255, 0),
                  max(2, gallery.shape[1] // 300))

    # 顯示比較圖
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for ax, im in zip(axes, [marked, art, result]):
        ax.imshow(to_rgb(im))
        ax.axis("off")
    plt.tight_layout()
    # 存檔的比較圖不加文字
    plt.savefig(os.path.join(out_dir, f"{g_name}_with_{a_name}_summary.png"), dpi=120)
    print(f"結果已存到：{out_dir}")

    # 視窗顯示時才加上標題
    titles = ["Gallery (selected frame)", "New painting", "Result"]
    for ax, title in zip(axes, titles):
        ax.set_title(title)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
