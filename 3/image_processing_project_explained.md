# image_processing_project.py 程式詳細說明

本程式讀入一張影像，依序做 **打光 → 取樣 → 量化** 三種處理，把每一步的結果存檔，並用 matplotlib 將四個階段並排顯示。

以下逐行說明每一行在做什麼、用到的 Python／NumPy 語法，並用實際數字示範計算過程。
示範假設讀入一張 **512×512 的彩色圖**，參數都用預設值。

---

## 一、匯入模組（第 1–4 行）

```python
import os
import numpy as np
import cv2
import matplotlib.pyplot as plt
```

| 模組 | 在這支程式的用途 |
|---|---|
| `os` | 組合路徑（`os.path.join`）、判斷檔案是否存在（`os.path.isfile`）、建立資料夾（`os.makedirs`） |
| `numpy`（簡稱 `np`） | 影像在 OpenCV 裡就是 NumPy 陣列。這裡用 `np.dstack` 把三個通道疊起來 |
| `cv2` | OpenCV：讀圖、存圖、色彩空間轉換 |
| `matplotlib.pyplot`（簡稱 `plt`） | 把四張圖畫在同一個視窗 |

`as np`、`as plt` 是取別名，之後打 `np.xxx` 就好，不用寫 `numpy.xxx`。

---

## 二、中文字型設定（第 6–8 行）

```python
plt.rcParams["font.sans-serif"] = ["Microsoft JhengHei", "Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
```

- `plt.rcParams` 是 matplotlib 的全域設定，類似一本字典。
- matplotlib 預設用 `DejaVu Sans`，這個字型沒有中文字，中文標題會變成「□□□」。
- 這裡給一串候選字型，matplotlib **由左到右**找第一個電腦裡有的：微軟正黑體 → 微軟雅黑 → 黑體 → 都沒有才用 DejaVu Sans。
- `axes.unicode_minus = False`：換成中文字型後，Unicode 的負號「−」可能顯示不出來，這行讓它改用一般的減號「-」。

---

## 三、匯入課本函式（第 11–13 行）

```python
from image_formation_model import image_formation_model
from image_downsampling import image_downsampling
from image_quantization import image_quantization
```

語法是 `from 檔名 import 函式名`：從同資料夾的課本檔案拿出同名的函式，不在這支程式裡重寫。
這三個課本檔案底部都有 `if __name__ == "__main__":`，所以被 import 時不會執行它們自己的 `main()`，只會拿到函式。

| 函式 | 作用 |
|---|---|
| `image_formation_model(f, x0, y0, sigma)` | 以 `(x0, y0)` 為中心算出高斯光照，再乘上每個像素。中心最亮，越往外越暗。只能處理三通道彩色圖。 |
| `image_downsampling(f, rate)` | 每隔 `rate` 個像素取一個點，長寬都縮成 1/rate。只能處理單通道。 |
| `image_quantization(f, bits)` | 把 0–255 分成 `2^bits` 個等級，每個像素對應到所屬等級的代表值。灰階、彩色都能用。 |

---

## 四、`to_rgb`：BGR 轉 RGB（第 16–21 行）

```python
def to_rgb(img):
    if img.ndim == 3:
        if img.shape[2] == 4:
            img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return img
```

**先認識影像陣列的形狀：**

| 影像類型 | `img.ndim`（維度數） | `img.shape` |
|---|---|---|
| 灰階 | 2 | `(512, 512)` → (列數, 行數) |
| 彩色 | 3 | `(512, 512, 3)` → (列數, 行數, 通道數) |
| 含透明 | 3 | `(512, 512, 4)` |

**為什麼要轉換：** OpenCV 的通道順序是 **B、G、R**，matplotlib 認的是 **R、G、B**。一個紅色像素在 OpenCV 裡是 `[0, 0, 255]`，matplotlib 會把它當成 R=0、B=255，畫出來變成藍色。

**流程：**
1. `ndim == 3` 代表彩色圖才需要處理。
2. 如果有 4 個通道，先用 `BGRA2BGR` 去掉透明通道 A。
3. 用 `BGR2RGB` 把第 0 個和第 2 個通道對調後回傳。
4. 灰階圖只有一個通道，沒有順序問題，原樣回傳。

---

## 五、`ask`：安全地讀取使用者輸入（第 24–36 行）

```python
def ask(prompt, cast, default, valid):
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
```

**四個參數：**

| 參數 | 意義 | 範例 |
|---|---|---|
| `prompt` | 顯示的提示文字 | `"量化位元數（1 ~ 8）"` |
| `cast` | 要轉成的型別，本身是一個函式 | `int` 或 `float` |
| `default` | 按 Enter 時的預設值 | `3` |
| `valid` | 檢查範圍的函式，回傳 True/False | `lambda v: 1 <= v <= 8` |

**逐行：**
- `while True:` 無限迴圈，只有 `return` 才會離開。也就是說，沒輸入正確就一直問。
- `f"{prompt} [預設 {default}]："` 是 **f-string**，`{}` 裡的變數會被替換成值。畫面顯示：`量化位元數（1 ~ 8） [預設 3]：`
- `.strip()` 去掉前後空白。
- `if s == ""`：什麼都沒打直接按 Enter，就回傳預設值。
- `cast(s)`：`s` 是字串 `"5"`，`int("5")` 會得到整數 `5`。
- 如果輸入 `"abc"`，`int("abc")` 會丟出 **`ValueError`**，被 `except` 接住。`pass` 表示什麼都不做，往下走。
- `valid(v)` 不成立（例如輸入 `9`）時不會 return，也往下走。
- 兩種錯誤都會走到最後一行，印出錯誤訊息，然後回到迴圈開頭重問。

**`lambda` 是什麼：** 一行寫完的小函式。`lambda v: v > 0` 等同於：

```python
def check(v):
    return v > 0
```

---

## 六、`main()`：讀取影像（第 40–55 行）

```python
base_dir = os.path.dirname(os.path.abspath(__file__))
```

- `__file__`：這支 .py 檔的路徑。
- `os.path.abspath` 轉成絕對路徑：`D:\AI_Vision\3\image_processing_project.py`
- `os.path.dirname` 取出所在資料夾：`D:\AI_Vision\3`

這樣做是為了不管你在哪個資料夾執行 `python ...`，都能以程式所在的資料夾為基準找圖。

```python
path = input("請輸入影像檔名或路徑（例如 milkfrog.jpg）：").strip().strip('"')
```

第一個 `.strip()` 去掉空白，第二個 `.strip('"')` 去掉前後的雙引號。Windows「複製為路徑」會得到 `"D:\...\a.jpg"`，貼上時也能用。

```python
if not os.path.isabs(path):
    path = os.path.join(base_dir, path)
```

- 只輸入 `milkfrog.jpg`（相對路徑）時，接到程式資料夾後面，變成 `D:\AI_Vision\3\milkfrog.jpg`。
- 輸入完整路徑就不動。

```python
img = cv2.imread(path, cv2.IMREAD_UNCHANGED) if os.path.isfile(path) else None
```

- 這是 **條件運算式**：`A if 條件 else B`。
- 檔案存在才讀，不存在直接給 `None`。
- `IMREAD_UNCHANGED`：照原樣讀。灰階圖讀成 2 維、彩色讀成 3 維、有透明就讀成 4 通道。預設的 `imread` 會把所有圖都強制轉成 3 通道彩色，灰階圖就會被誤判成彩色。
- 就算檔案存在，格式壞掉或不支援時 `imread` 也會回傳 `None`，所以下一行還要再檢查一次。
- 注意：`cv2.imread` 在 Windows 上讀不了含中文的路徑，路徑和檔名請維持英文。

```python
if img is not None:
    break
```

讀成功就用 `break` 跳出迴圈，否則印錯誤訊息後重問。

```python
if img.ndim == 3 and img.shape[2] == 4:
    img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
```

去掉透明通道，因為課本的打光函式只處理 3 個通道。

```python
nr, nc = img.shape[:2]
print(f"影像大小：{nr} x {nc}，{'彩色' if img.ndim == 3 else '灰階'}")
```

- `img.shape[:2]` 是**切片**，只取前兩個值 `(512, 512)`，不管有沒有第三維。
- `nr, nc = ...` 是**拆包**，兩個值分別放進兩個變數。
- `nr` = number of rows（列數＝高度），`nc` = number of columns（行數＝寬度）。
- 輸出：`影像大小：512 x 512，彩色`

---

## 七、輸入參數（第 58–62 行）

```python
sigma = ask("打光半徑 sigma（> 0）", float, 400.0, lambda v: v > 0)
x0 = ask(f"光源中心列座標 x0（0 ~ {nr - 1}）", int, nr // 2, lambda v: 0 <= v < nr)
y0 = ask(f"光源中心行座標 y0（0 ~ {nc - 1}）", int, nc // 2, lambda v: 0 <= v < nc)
rate = ask(f"取樣率（1 ~ {min(nr, nc)} 的整數）", int, 2, lambda v: 1 <= v <= min(nr, nc))
bits = ask("量化位元數（1 ~ 8）", int, 3, lambda v: 1 <= v <= 8)
```

| 變數 | 型別 | 預設值（512×512 時） | 合法範圍 | 為什麼這樣限制 |
|---|---|---|---|---|
| `sigma` | float | 400.0 | > 0 | 公式裡要除以 σ²，σ=0 會除以零 |
| `x0` | int | 256 | 0 ~ 511 | 光源中心要在影像內 |
| `y0` | int | 256 | 0 ~ 511 | 同上 |
| `rate` | int | 2 | 1 ~ 512 | rate 大於邊長時，縮小後的尺寸會變成 0 |
| `bits` | int | 3 | 1 ~ 8 | 像素只有 8 bits（0~255），bits=0 時課本公式會除以零 |

- `nr // 2` 是**整數除法**：`512 // 2 = 256`，`511 // 2 = 255`，捨去小數，因為座標必須是整數。
- `0 <= v < nr` 是 Python 的**連續比較**，等同 `0 <= v and v < nr`。

---

## 八、影像處理三步驟（第 66–78 行）

### 步驟 1：打光（Image Formation Model）

```python
if img.ndim == 2:
    img_light = image_formation_model(cv2.cvtColor(img, cv2.COLOR_GRAY2BGR), x0, y0, sigma)[:, :, 0]
else:
    img_light = image_formation_model(img, x0, y0, sigma)
```

**原理**：成像模型 `f(x,y) = i(x,y) × r(x,y)`，也就是影像 = 光照強度 × 物體反射率。課本用高斯函數模擬一盞聚光燈：

$$ i(x,y) = \exp\left(-\frac{(x-x_0)^2 + (y-y_0)^2}{2\sigma^2}\right) $$

每個像素的新值 = 原值 × i(x,y)。

**數字示範**（σ=400，中心 (256,256)）：

| 位置 | 距離² | 光照 i | 原值 200 → 新值 |
|---|---|---|---|
| 中心 (256,256) | 0 | exp(0) = **1.000** | 200 |
| 上緣中點 (0,256) | 256² = 65536 | exp(−65536/320000) = **0.815** | 163 |
| 左上角 (0,0) | 2×256² = 131072 | exp(−0.4096) = **0.664** | 133 |

σ 越大，分母越大，光照衰減越慢，整張圖越亮越均勻。σ 越小，越像一個小光點，四周越暗。

**灰階圖的處理**：課本函式裡寫死 `for k in range(3)`，會存取 `f[x,y,k]`，灰階圖沒有第三維，執行會出錯。所以：

1. `cv2.COLOR_GRAY2BGR` 把灰階複製成三個一樣的通道，`(512,512)` 變成 `(512,512,3)`。
2. 打光。
3. `[:, :, 0]` 只取第 0 個通道，變回 `(512,512)`。`:` 代表這一維全部都要。

### 步驟 2：取樣（Downsampling）

```python
if img_light.ndim == 3:
    img_down = np.dstack([image_downsampling(img_light[:, :, k], rate) for k in range(3)])
else:
    img_down = image_downsampling(img_light, rate)
```

**原理**：課本函式的核心是 `g[x,y] = f[x*rate, y*rate]`，每隔 `rate` 個像素挑一個。rate=2 時挑第 0、2、4、6… 列和行，512×512 變成 256×256。資訊量變成 1/4，細節（例如頭髮、紋路）會出現鋸齒。

**彩色圖的處理**：課本函式用 `np.zeros([nr_s, nc_s])` 建立 **2 維**的輸出，只能裝單通道。所以：

- `img_light[:, :, k]` 取出第 k 個通道（k = 0, 1, 2，分別是 B, G, R），每個都是 `(512,512)`。
- `[... for k in range(3)]` 是**串列生成式**，產生三個取樣後的 `(256,256)` 陣列。
- `np.dstack` 沿著第三維（depth）疊起來，得到 `(256,256,3)`。

### 步驟 3：量化（Quantization）

```python
img_quant = image_quantization(img_down, bits)
```

**原理**：把 256 個亮度等級壓縮成 2^bits 個。以 bits=3 為例：

- `levels = 2³ = 8` 個等級
- `interval = 256 / 8 = 32`：每 32 個原始值歸成一組
- `gray_level_interval = 255 / 7 ≈ 36.43`：輸出等級之間的間距，讓最亮的一級剛好是 255

| 原始值範圍 | 第幾級 l | 輸出值 round(l × 36.43) |
|---|---|---|
| 0 ~ 31 | 0 | 0 |
| 32 ~ 63 | 1 | 36 |
| 64 ~ 95 | 2 | 73 |
| 96 ~ 127 | 3 | 109 |
| … | … | … |
| 224 ~ 255 | 7 | 255 |

例如原值 100 會變成 109。量化後，原本平滑的漸層（例如天空、臉頰）會出現一圈一圈的色帶，稱為 **false contouring（假輪廓）**。

**為什麼彩色可以直接用**：課本用查表 `table[f[x,y]]`。彩色時 `f[x,y]` 是 `[B,G,R]` 三個數字，NumPy 允許用陣列當索引，會一次查出三個值，所以不用拆通道。

> **補充**：`image_quantization.py` 的判斷式寫成 `l < (l + 1) * interval`，這個條件永遠成立，原意應該是 `k < (l + 1) * interval`。不過迴圈會一路覆寫到最後一個符合 `k >= l * interval` 的等級，結果剛好還是正確的，所以不影響輸出。

---

## 九、儲存結果（第 81–90 行）

```python
out_dir = os.path.join(base_dir, "results")
os.makedirs(out_dir, exist_ok=True)
```

建立 `D:\AI_Vision\3\results`。`exist_ok=True` 表示資料夾已存在時不報錯。

```python
name = os.path.splitext(os.path.basename(path))[0]
```

- `basename`：`D:\AI_Vision\3\milkfrog.jpg` → `milkfrog.jpg`
- `splitext`：拆成 `("milkfrog", ".jpg")`，`[0]` 取檔名 `milkfrog`

```python
outputs = {
    f"{name}_1_lighting_sigma{sigma:g}.png": img_light,
    f"{name}_2_downsampling_x{rate}.png": img_down,
    f"{name}_3_quantization_{bits}bits.png": img_quant,
}
```

- 這是一個**字典**，鍵是檔名，值是影像。
- `{sigma:g}` 是格式化寫法，會去掉多餘的小數：`400.0` → `400`，`12.5` → `12.5`。
- 產生的檔名：
  - `milkfrog_1_lighting_sigma400.png`
  - `milkfrog_2_downsampling_x2.png`
  - `milkfrog_3_quantization_3bits.png`
- 前面的 `_1_`、`_2_`、`_3_` 讓檔案在資料夾裡照處理順序排列。

```python
for fname, im in outputs.items():
    cv2.imwrite(os.path.join(out_dir, fname), im)
```

- `.items()` 同時取出鍵和值。
- 存成 **PNG**（無失真壓縮）。如果存成 JPG，有損壓縮會產生新的雜訊，量化後「只有 8 種值」的效果會被破壞。

---

## 十、matplotlib 顯示（第 93–113 行）

```python
level_text = f"每通道 {2 ** bits} 階" if img.ndim == 3 else f"{2 ** bits} 個灰階"
```

`**` 是次方，`2 ** 3 = 8`。彩色圖顯示「每通道 8 階」，灰階圖顯示「8 個灰階」。

```python
items = [
    (img, f"原始影像\n{nr}x{nc}"),
    (img_light, f"打光 sigma={sigma:g}\n中心=({x0},{y0})"),
    (img_down, f"取樣 1/{rate}\n{img_down.shape[0]}x{img_down.shape[1]}"),
    (img_quant, f"量化 {bits} bits\n{level_text}"),
]
```

一個串列，每個元素是 **(影像, 標題)** 的 tuple。`\n` 讓標題換行。

```python
fig, axes = plt.subplots(1, 4, figsize=(16, 4.8))
```

- 建立 1 列 4 欄的子圖。`fig` 是整張畫布，`axes` 是四個格子組成的陣列。
- `figsize=(16, 4.8)` 單位是英吋，寬而扁，剛好放四張正方形的圖加上標題。

```python
for ax, (im, title) in zip(axes, items):
```

- `zip` 把兩個串列**一對一配對**：第 1 格配原圖、第 2 格配打光…
- `(im, title)` 同時把 tuple 拆包。

```python
ax.imshow(to_rgb(im), cmap="gray", vmin=0, vmax=255, interpolation="nearest")
```

| 參數 | 作用 | 不設定會怎樣 |
|---|---|---|
| `to_rgb(im)` | BGR → RGB | 彩色圖紅藍顛倒 |
| `cmap="gray"` | 單通道圖用灰色顯示（彩色圖會忽略這個參數） | 灰階圖顯示成藍綠黃的 viridis 色表 |
| `vmin=0, vmax=255` | 固定 0 對應黑、255 對應白 | matplotlib 會把圖中最小值當黑、最大值當白，自動拉伸對比，打光變暗的效果就看不出來 |
| `interpolation="nearest"` | 放大顯示時直接複製最近的像素 | 預設會做平滑，取樣後的鋸齒、像素格子會被模糊掉 |

另外，256×256 的取樣圖放在和 512×512 原圖一樣大的格子裡，會被放大 2 倍顯示，所以格子感特別明顯，這正是要觀察的效果。

```python
ax.set_title(title)
ax.axis("off")
```

設定標題，隱藏座標刻度。

```python
fig.tight_layout()
summary_path = os.path.join(out_dir, f"{name}_summary.png")
fig.savefig(summary_path, dpi=150)
```

- `tight_layout()` 自動調整間距，避免標題互相重疊。
- 存成 `milkfrog_summary.png`，`dpi=150` 表示每英吋 150 像素，16×4.8 英吋存出來大約 2400×720 像素。
- **`savefig` 必須在 `show()` 之前**，因為關掉視窗後畫布會被清空。

```python
print("\n已儲存到", out_dir)
for fname in list(outputs) + [os.path.basename(summary_path)]:
    print("  ", fname)
plt.show()
```

- `list(outputs)` 會取出字典所有的**鍵**，也就是三個檔名，再加上 summary 的檔名，一起印出。
- `plt.show()` 開啟視窗，程式會停在這裡，直到你關掉視窗才結束。

---

## 十一、程式進入點（第 116–117 行）

```python
if __name__ == "__main__":
    main()
```

- 直接執行 `python image_processing_project.py` 時，`__name__` 是 `"__main__"`，會呼叫 `main()`。
- 被其他檔案 `import` 時，`__name__` 是模組名稱，不會自動執行。課本三個檔案也用同樣的寫法，所以第 11–13 行 import 時不會跳出它們自己的示範視窗。

---

## 整體資料流（512×512 彩色、預設參數）

```
原圖 (512,512,3)
  │ 打光：每個像素 × 高斯光照（中心 1.0，角落 0.66）
  ▼
img_light (512,512,3)
  │ 取樣：每隔 2 點取 1 點
  ▼
img_down (256,256,3)
  │ 量化：每通道 256 階 → 8 階
  ▼
img_quant (256,256,3)
```

三個步驟是**串接**的：量化的輸入是已經縮小的圖，而縮小的輸入是已經打過光的圖。所以最後一張圖同時帶有三種效果：四周變暗、有鋸齒、有色帶。
