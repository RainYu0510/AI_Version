import numpy as np
import cv2

# 3. Sobel operator（邊緣偵測二）：梯度強度 |Gx| + |Gy|
def image_gradient( f ):
	gx = cv2.Sobel( f, cv2.CV_32F, 1, 0, ksize = 3 )
	gy = cv2.Sobel( f, cv2.CV_32F, 0, 1, ksize = 3 )
	mag = abs( gx ) + abs( gy )
	g = np.uint8( np.clip( mag, 0, 255 ) )
	return g

# 將邊緣強度圖二值化（Otsu 自動門檻），得到白色邊緣、黑色背景
def binarize( f ):
	_, g = cv2.threshold( f, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU )
	return g
