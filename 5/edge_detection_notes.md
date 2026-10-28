# 影像邊緣偵測：作業筆記

程式：[edge_detection.py](edge_detection.py)
執行：`python edge_detection.py`（會開視窗，按任意鍵切換 m = 3 → 5 → 7）

---

## 先搞懂一件事：什麼是「邊緣」？

一張灰階照片，其實就是一大格數字，每個像素一個 0～255 的亮度（0 = 黑，255 = 白）。

```text
10  10  10  100  100  100
10  10  10  100  100  100
10  10  10  100  100  100
          ↑
   這裡亮度突然從 10 跳到 100 → 這就是「邊緣」
```

**邊緣 = 亮度突然變化的地方。**
找邊緣的方法很簡單：**拿相鄰像素相減**。差很多的地方就是邊緣，差不多的地方就不是。

---

## 所有方法共用的原理：kernel（遮罩）

三種方法都是同一招：拿一個 **3×3 的小格子（kernel）** 在照片上一格一格滑過去。
在每個位置，把**周圍 9 個像素 × kernel 上的數字，全部加起來**，當作新的像素值。

kernel 上的數字不同，效果就不同：

| kernel | 效果 |
|---|---|
| 全部都是 1/9 | 取平均 → **模糊**（去雜訊） |
| 有正有負，加起來 = 0 | 相減 → **找邊緣** |

---

## 1. 平滑濾波：去除雜訊

```python
def smooth( f, m ):
	g = cv2.blur( f, ( m, m ) )
	return g
```

**做什麼**：每個像素換成周圍 m×m 個像素的**平均值**。

**為什麼要做**：照片上的雜訊（小白點、小黑點）也是「亮度突然變化」，找邊緣時會被誤認成邊緣。先模糊一下，雜訊就會被抹掉。

**m 的大小**：

| m | 效果 |
|---|---|
| 3 | 輕微模糊，雜訊去得少，細節保留多 |
| 5 | 中間 |
| 7 | 很模糊，雜訊去得多，但真正的邊緣也會變模糊 |

---

## 2. Laplacian：邊緣偵測（一）

```python
def laplacian( f ):
	temp = cv2.Laplacian( f, cv2.CV_32F )                       # ① 計算 Laplacian
	temp = np.abs( temp )                                       # ② 取絕對值
	g = cv2.normalize( temp, None, 0, 255, cv2.NORM_MINMAX )    # ③ 拉到 0～255
	g = np.uint8( g )                                           # ④ 轉回影像格式
	return g
```

它用的 kernel：

```text
 0   1   0
 1  -4   1
 0   1   0
```

意思是：**上下左右四個鄰居加起來，減掉 4 倍的自己**。

- 平坦的地方：鄰居都跟自己一樣 → 結果 = 0（黑色）
- 邊緣的地方：鄰居跟自己差很多 → 結果很大（白色）

**每一行在做什麼：**

| | 程式 | 為什麼 |
|---|---|---|
| ① | `cv2.CV_32F` | 計算結果**會有負數**（例如 −90），一般影像格式（0～255）存不下負數，所以先用小數格式存 |
| ② | `np.abs` | 邊緣的一側是正、另一側是負，取絕對值讓**兩邊都變白** |
| ③ | `cv2.normalize` | 模糊過後數值很小、整張圖很暗，拉伸到 0～255 才看得清楚 |
| ④ | `np.uint8` | 轉回一般影像格式才能顯示 |

**缺點**：對雜訊**非常敏感**。

---

## 2. Composite Laplacian：銳化

```python
def composite_laplacian( f ):
	kernel = np.array( [ [ -1, -1, -1 ],
						 [ -1,  9, -1 ],
						 [ -1, -1, -1 ] ] )
	temp = cv2.filter2D( f, cv2.CV_32F, kernel )    # 用自己定義的 kernel 做運算
	g = np.uint8( np.clip( temp, 0, 255 ) )         # 小於 0 的變 0，大於 255 的變 255
	return g
```

**做什麼**：**原圖 − Laplacian**，讓邊緣更明顯，照片看起來更清晰。

**kernel 的意思**：中間是 9、周圍是 −1，加起來 = 1。

- 平坦的地方：亮度不變
- 邊緣的地方：**暗的那側變更暗、亮的那側變更亮** → 看起來更銳利

> `cv2.filter2D` 可以用**任何自己寫的 kernel**。

---

## 3. Sobel：邊緣偵測（二）

```python
def sobel( f ):
	gx = cv2.Sobel( f, cv2.CV_32F, 1, 0, ksize = 3 )    # 左右方向的變化
	gy = cv2.Sobel( f, cv2.CV_32F, 0, 1, ksize = 3 )    # 上下方向的變化
	magnitude = abs( gx ) + abs( gy )                   # 兩個方向合起來 = 邊緣強度
	g = np.uint8( np.clip( magnitude, 0, 255 ) )
	return g
```

它用**兩個** kernel：

```text
   gx（右邊 − 左邊）        gy（下面 − 上面）
  -1   0   1               -1  -2  -1
  -2   0   2                0   0   0
  -1   0   1                1   2   1
```

- `gx`：找**直的**邊緣（左右亮度不同）
- `gy`：找**橫的**邊緣（上下亮度不同）
- 兩個加起來，任何方向的邊緣都找得到

**為什麼比 Laplacian 不怕雜訊**：kernel 裡的 `1, 2, 1` 等於順便做了一點平均（模糊），所以單一雜訊點的影響比較小。

---

## 主程式

```python
def main( ):
	img = cv2.imread( "Osaka.bmp", 0 )		# 0 = 讀成灰階
	cv2.imshow( "Original Image", img )
	cv2.imshow( "Composite Laplacian", composite_laplacian( img ) )

	for m in [ 3, 5, 7 ]:
		img2 = smooth( img, m )                     # 步驟 1：先去雜訊
		cv2.imshow( "Smooth", img2 )
		cv2.imshow( "Laplacian", laplacian( img2 ) )    # 步驟 2：Laplacian 找邊緣
		cv2.imshow( "Sobel", sobel( img2 ) )            # 步驟 3：Sobel 找邊緣
		print( "m =", m, "，按任意鍵看下一個" )
		cv2.waitKey( 0 )
```

流程就是：**讀圖 → 平滑 → 找邊緣**，m 換成 3、5、7 各做一次。

> 想換照片，就把 `"Osaka.bmp"` 改成 `"Lenna_Salt_Pepper.bmp"` 或 `"track.jpg"`。

---

## 結果比較（可以寫進報告）

| | Laplacian | Sobel |
|---|---|---|
| 原理 | 鄰居加起來減自己 | 右減左、下減上 |
| 雜訊 | **很怕**，雜訊點會變成一堆白點 | 比較不怕 |
| 邊緣樣子 | 細細的線 | 比較粗、比較連續 |
| 比較適合 | 銳化 | 找邊緣 |

**觀察：**
- **Lenna_Salt_Pepper.bmp**（有雜訊）：Laplacian 的結果滿是白點，Sobel 加上 5×5 或 7×7 平滑後輪廓很清楚。
- **Osaka.bmp**（建築）：m 越大，邊緣越連續，但細節（窗戶、瓦片）越少。
- **track.jpg**（鐵軌）：地上碎石的紋理也會被當成邊緣，平滑也去不掉。

**結論：**
1. 找邊緣前要**先平滑**，不然雜訊會被當成邊緣。
2. m 越大雜訊越少，但邊緣也越模糊，要取平衡。
3. **Sobel 比 Laplacian 適合找邊緣**；Laplacian 比較適合拿來**銳化**。
