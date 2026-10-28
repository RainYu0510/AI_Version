import numpy as np
import cv2

filename = input("Please enter filename: ")
img = cv2.imread(filename, -1)
if img is None:
    print("讀取失敗，請確認檔名與路徑")
    exit()

nr, nc = img.shape[:2] # 取影像高度、寬度
N = 8 # 棋盤格數

# 產生 8x8 棋盤（用浮點數計算格子邊界，避免整數除法留下未填滿的邊緣）
board = np.zeros((nr, nc), dtype="uint8") # dtype="uint8" : 讓值域落在0~255
bh, bw = nr / N, nc / N  # bh = block height(每隔高度)，bw = block width(每格高度)
for i in range(N):
    for j in range(N):
        if (i + j) % 2 == 0:
            board[int(i*bh):int((i+1)*bh), int(j*bw):int((j+1)*bw)] = 255

# 進階：白格露出照片，黑格遮成全黑
result = cv2.bitwise_and(img, img, mask=board)

cv2.imwrite("chessboard.jpg", board)
cv2.imwrite("masked.jpg", result)