import numpy as np
import cv2

# 2-1. Laplacian operator（邊緣偵測一）
def laplacian( f ):
	temp = cv2.Laplacian( f, cv2.CV_32F ) + 128 # 把 0 移到中間的灰色
	g = np.uint8( np.clip( temp, 0, 255 ) ) # 把超過 0~255 的值截掉
	return g

# 2-2. Composite Laplacian（影像銳化）：g = f - Laplacian(f)
def composite_laplacian( f ):
	kernel = np.array( [ [  0, -1,  0 ],
	                     [ -1,  5, -1 ],
	                     [  0, -1,  0 ] ] )
	g = cv2.filter2D( f, -1, kernel )
	return g
