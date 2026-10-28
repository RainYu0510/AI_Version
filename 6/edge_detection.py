# 流程：讀圖 → 中值濾波去雜訊 → Laplacian / 銳化 → Sobel → 二值化
# 用法：python edge_detection.py              處理資料夾裡所有圖片
#       python edge_detection.py 圖片檔名     只處理指定的圖片
import sys
import os
import glob
import cv2

# 匯入 filters 資料夾裡的函式
from filters import ( median_filtering,
                      laplacian, composite_laplacian,
                      image_gradient, binarize )

# 對一張圖片做完整的邊緣偵測，結果存到 output/圖片名稱/
def edge_detection( filename ):
	# 1. 讀取影像
	#    讀不到就跳過
	#    彩色圖（3 個通道）轉成灰階，因為邊緣偵測只看亮度
	img1 = cv2.imread( filename, -1 )
	if img1 is None:
		print( "無法讀取影像：", filename )
		return
	if img1.ndim == 3:
		img1 = cv2.cvtColor( img1, cv2.COLOR_BGR2GRAY )

	# 2. 輸出資料夾：output/圖片名稱/
	#    例如 Osaka.bmp → output/Osaka/
	name = os.path.splitext( os.path.basename( filename ) )[ 0 ]
	out_dir = os.path.join( "output", name )

	# 3. 對 m = 3, 5, 7 各做一次完整的邊緣偵測
	for m in ( 3, 5, 7 ):
		# 3-1. 核心流程
		smooth = median_filtering( img1, m )			# 中值濾波：去除雜訊
		lap = laplacian( smooth )					# Laplacian：邊緣偵測一
		sharp = composite_laplacian( smooth )		# Composite Laplacian：銳化
		sobel = image_gradient( sharp )				# Sobel：邊緣偵測二（在銳化後的影像上做）
		edges = binarize( sobel )					# Otsu 二值化：得到黑底白邊的最終邊緣圖

		# 3-2. 存檔：每種卷積各自一個資料夾
		#      例如 output/Osaka/sobel/Osaka_m3_sobel.png
		results = { "smooth": smooth, "laplacian": lap, "sharpened": sharp,
		            "sobel": sobel, "edges": edges }
		for key, img in results.items( ):
			sub_dir = os.path.join( out_dir, key )
			os.makedirs( sub_dir, exist_ok = True )
			cv2.imwrite( os.path.join( sub_dir, f"{name}_m{m}_{key}.png" ), img )

	# 4. 印出結果存放的位置
	print( "結果已存到", os.path.abspath( out_dir ) )

def main( ):
	# 有給檔名就處理指定的圖片；沒給就處理資料夾裡所有 .bmp / .jpg / .png
	if len( sys.argv ) > 1:
		filenames = sys.argv[ 1: ]
	else:
		filenames = sorted( glob.glob( "*.bmp" ) + glob.glob( "*.jpg" ) + glob.glob( "*.png" ) )

	for filename in filenames:
		edge_detection( filename )

if __name__ == "__main__":
	main( )
