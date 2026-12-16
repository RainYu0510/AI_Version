# 流程：讀圖 → 灰階
#       ├─ 高斯模糊 → Canny 邊緣 →（只留感興趣區域）→ Hough 直線偵測（HoughLinesP）→ 畫藍色線段
#       └─ 中值濾波 → Hough 圓偵測（HoughCircles）→ 去掉同心圓 → 畫綠色圓、紅色圓心
#       兩種結果畫在同一張圖上
import sys
import os
import glob
import math
import numpy as np
import cv2

# 參數表
# 不同圖片需要的參數不一樣：
#   Cans 水珠、文字很多，要「嚴格」才不會冒出假直線、假圓
#   Traffic_Lanes 的虛線每段很短，要「敏感」才抓得到
# 所以預設用嚴格的參數，個別圖片再覆蓋需要改的項目
DEFAULT_PARAMS = {
	# 直線
	"canny":        ( 100, 250 ),	# Canny 低／高門檻
	"line_votes":   120,			# 至少幾票才算一條直線
	"min_line_len": 1/4,			# 線段最短長度（佔短邊的比例）
	"max_line_gap": 5,				# 線段中間斷開幾像素內，視為同一條
	"roi_top":      0.0,			# 只在這個高度比例以下找直線（0 = 整張圖）
	# 圓
	"circle_blur":  9,				# 中值濾波大小：把水珠、文字抹掉
	"circle_score": 0.85,			# 圓的完整度（0~1）：越接近 1 越嚴格
	"min_radius":   1/8,			# 半徑範圍（佔短邊的比例）
	"max_radius":   1/2,
}

IMAGE_PARAMS = {
	"Traffic_Lanes": {
		"canny":        ( 50, 150 ),	# 門檻降低：虛線的邊緣比較弱
		"line_votes":   30,				# 一段虛線只有幾十個邊緣點
		"min_line_len": 30 / 540,		# 約 30 像素
		"max_line_gap": 20,
		"roi_top":      0.6,			# 只看下方 40% 的路面，避開樹林、山稜線
	},
}

def get_params( name ):
	params = dict( DEFAULT_PARAMS )
	params.update( IMAGE_PARAMS.get( name, { } ) )
	return params

# 直線偵測 : Canny 取邊緣，再用機率式 Hough 轉換找線段，回傳 (邊緣圖, 線段 [x1,y1,x2,y2])
def detect_lines( gray, p ):
	blur = cv2.GaussianBlur( gray, ( 5, 5 ), 0 )
	edges = cv2.Canny( blur, *p[ "canny" ] )

	# 感興趣區域：上方的邊緣全部清掉，不參加投票
	h = gray.shape[ 0 ]
	edges[ : int( h * p[ "roi_top" ] ) ] = 0

	size = min( gray.shape )
	lines = cv2.HoughLinesP( edges, 1, math.pi/180.0, p[ "line_votes" ],
	                         minLineLength = int( size * p[ "min_line_len" ] ),
	                         maxLineGap = p[ "max_line_gap" ] )
	if lines is not None:
		lines = lines.reshape( -1, 4 )		# OpenCV 4 是 (N,1,4)、OpenCV 5 是 (N,4)，統一成 (N,4)
	return edges, lines

# 圓偵測 : 用 HOUGH_GRADIENT_ALT（改良版），param2 是「有多圓」的分數（0~1），
# 比原本 HOUGH_GRADIENT 的票數門檻更不容易被雜訊騙到，回傳圓 [x,y,r]
def detect_circles( gray, p ):
	blur = cv2.medianBlur( gray, p[ "circle_blur" ] )
	size = min( gray.shape )
	circles = cv2.HoughCircles( blur, cv2.HOUGH_GRADIENT_ALT, 1.5,
	                            size // 4,				# 兩個圓心的最小距離
	                            param1 = 300,			# Canny 高門檻
	                            param2 = p[ "circle_score" ],
	                            minRadius = int( size * p[ "min_radius" ] ),
	                            maxRadius = int( size * p[ "max_radius" ] ) )
	if circles is None:
		return None

	# 同一個罐頭的內緣、外緣會被當成兩個同心圓：圓心太近的只留最大的
	keep = [ ]
	for x, y, r in sorted( circles.reshape( -1, 3 ).tolist( ), key = lambda c: -c[ 2 ] ):
		if all( math.hypot( x - kx, y - ky ) > kr * 0.5 for kx, ky, kr in keep ):
			keep.append( ( x, y, r ) )
	return np.array( keep )

# 主流程 : 對一張圖片做直線 + 圓偵測，結果存到 output/圖片名稱/
def line_circle_detection( filename, show = True ):
	# 1. 讀取影像（灰階圖轉成 BGR，才能畫彩色標記）
	img1 = cv2.imread( filename, -1 )
	if img1 is None:
		print( "無法讀取影像：", filename )
		return
	if img1.ndim == 2:
		img1 = cv2.cvtColor( img1, cv2.COLOR_GRAY2BGR )
	img2 = img1.copy( )
	gray = cv2.cvtColor( img1, cv2.COLOR_BGR2GRAY )		# 去雜訊在兩個偵測函式裡各自做

	name = os.path.splitext( os.path.basename( filename ) )[ 0 ]
	p = get_params( name )

	# 2. 直線偵測 → 畫藍色線段
	edges, lines = detect_lines( gray, p )
	n_lines = 0
	if lines is not None:
		n_lines = len( lines )
		for x1, y1, x2, y2 in lines:
			cv2.line( img2, ( int(x1), int(y1) ), ( int(x2), int(y2) ), ( 255, 0, 0 ), 2, cv2.LINE_AA )

	# 3. 圓偵測 → 畫綠色圓、紅色圓心
	circles = detect_circles( gray, p )
	n_circles = 0
	if circles is not None:
		n_circles = len( circles )
		for x, y, r in np.around( circles ).astype( int ):
			cv2.circle( img2, ( int(x), int(y) ), int(r), ( 0, 255, 0 ), 2 )
			cv2.circle( img2, ( int(x), int(y) ), 2, ( 0, 0, 255 ), 3 )

	# 4. 存檔：output/圖片名稱/
	out_dir = os.path.join( "output", name )
	os.makedirs( out_dir, exist_ok = True )
	cv2.imwrite( os.path.join( out_dir, f"{name}_edges.png" ), edges )
	cv2.imwrite( os.path.join( out_dir, f"{name}_lines_circles.png" ), img2 )
	print( f"{filename}：直線 {n_lines} 條、圓 {n_circles} 個，結果已存到 {os.path.abspath( out_dir )}" )

	# 5. 顯示
	if show:
		cv2.imshow( "Original Image", img1 )
		cv2.imshow( "Canny Edge Detection", edges )
		cv2.imshow( "Line & Circle Detection", img2 )
		cv2.waitKey( 0 )
		cv2.destroyAllWindows( )

def main( ):
	args = [ a for a in sys.argv[ 1: ] if a != "--no-show" ]
	show = "--no-show" not in sys.argv
	# 有給檔名就處理指定的圖片；沒給就處理資料夾裡所有 .bmp / .jpg / .png
	filenames = args if args else sorted( glob.glob( "*.bmp" ) + glob.glob( "*.jpg" ) + glob.glob( "*.png" ) )
	for filename in filenames:
		line_circle_detection( filename, show )

if __name__ == "__main__":
	main( )
