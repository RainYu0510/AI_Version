import numpy as np
import cv2

def image_downsampling( f, sampling_rate ): # 降採樣函式 : f 是輸入影像、sampling_rate 是取樣間距
	nr, nc = f.shape[:2] # 取得影像的列述 nr 、 行數 nc ， 只取前兩個額度 彩色影像的通道數不會被算進來
	nr_s, nc_s = nr  // sampling_rate, nc // sampling_rate
	g = np.zeros( [ nr_s, nc_s ], dtype = 'uint8' )  # 建立一張全黑的輸出影像 g，尺寸為 nr_s nc _s
	# uint8 代表每個像素是 0 到 255 的整數，這是灰階影像的標準格式

	for x in range( nr_s ): 
		for y in range( nc_s ):
			g[x,y] = f[x * sampling_rate, y * sampling_rate]
	return g
	
def main( ):
	img1 = cv2.imread( "Barbara.bmp", -1 )
	img2 = image_downsampling( img1, 2 )		
	cv2.imshow( "Original Image", img1 )
	cv2.imshow( "Downsampling by 2", img2 )					
	cv2.waitKey( 0 )

if __name__ == "__main__":
	main( )
