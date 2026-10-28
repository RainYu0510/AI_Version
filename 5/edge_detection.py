import os
import numpy as np
import cv2

# 1. 平滑濾波（去除雜訊）：m*m 平均濾波
def smooth( f, m ):
	g = cv2.blur( f, ( m, m ) )
	return g

# 2. Laplacian 邊緣偵測
def laplacian( f ):
	temp = cv2.Laplacian( f, cv2.CV_32F )
	temp = np.abs( temp )
	g = cv2.normalize( temp, None, 0, 255, cv2.NORM_MINMAX )
	g = np.uint8( g )
	return g

# 2. Composite Laplacian 銳化
def composite_laplacian( f ):
	kernel = np.array( [ [ -1, -1, -1 ],
						 [ -1,  9, -1 ],
						 [ -1, -1, -1 ] ] )
	temp = cv2.filter2D( f, cv2.CV_32F, kernel )
	g = np.uint8( np.clip( temp, 0, 255 ) )
	return g

# 3. Sobel 邊緣偵測
def sobel( f ):
	gx = cv2.Sobel( f, cv2.CV_32F, 1, 0, ksize = 3 )
	gy = cv2.Sobel( f, cv2.CV_32F, 0, 1, ksize = 3 )
	magnitude = abs( gx ) + abs( gy )
	g = np.uint8( np.clip( magnitude, 0, 255 ) )
	return g

def main( ):
	for filename in [ "Osaka.bmp", "Lenna_Salt_Pepper.bmp", "track.jpg" ]:
		name = filename.split( "." )[0]			# "Osaka.bmp" → "Osaka"
		folder = "result/" + name + "/"			# 每張圖一個資料夾，例如 "result/Osaka/"
		os.makedirs( folder, exist_ok = True )
		img = cv2.imread( filename, 0 )			# 0 = 讀成灰階

		img_sharp = composite_laplacian( img )
		cv2.imshow( "Original Image", img )
		cv2.imshow( "Composite Laplacian", img_sharp )
		cv2.imwrite( folder + "sharpen.png", img_sharp )

		for m in [ 3, 5, 7 ]:
			img2 = smooth( img, m )
			img_lap = laplacian( img2 )
			img_sobel = sobel( img2 )

			cv2.imshow( "Smooth", img2 )
			cv2.imshow( "Laplacian", img_lap )
			cv2.imshow( "Sobel", img_sobel )

			size = str( m ) + "x" + str( m )	# 例如 "3x3"
			cv2.imwrite( folder + "smooth_" + size + ".png", img2 )
			cv2.imwrite( folder + "laplacian_" + size + ".png", img_lap )
			cv2.imwrite( folder + "sobel_" + size + ".png", img_sobel )

			print( name, "m =", m, "，按任意鍵看下一個" )
			cv2.waitKey( 0 )

main( )
