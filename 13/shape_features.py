# 形狀特徵（A = 面積、P = 周長）：
#   面積     A      = 物件的像素數
#   幾何中心 (x̄, ȳ) = 物件所有像素座標的平均
#   緊密度   C      = P² / A
#   圓度量   R      = μR / (μR + σR)，μR、σR 為邊界點到幾何中心距離的平均值、標準差
import sys
import numpy as np
import cv2

def shape_features( binary, contour ):
	mask = np.zeros_like( binary )
	cv2.drawContours( mask, [ contour ], -1, 255, -1 )
	ys, xs = np.nonzero( mask )

	area = len( xs )
	cx, cy = xs.mean( ), ys.mean( )
	perimeter = cv2.arcLength( contour, True )
	compactness = perimeter ** 2 / area

	pts = contour.reshape( -1, 2 )
	dist = np.hypot( pts[ :, 0 ] - cx, pts[ :, 1 ] - cy )
	circularity = dist.mean( ) / ( dist.mean( ) + dist.std( ) )

	return area, ( cx, cy ), compactness, circularity

def main( ):
	filename = sys.argv[ 1 ] if len( sys.argv ) > 1 else "Shapes.bmp"
	img = cv2.imread( filename, 0 )
	_, binary = cv2.threshold( img, 127, 255, cv2.THRESH_BINARY )

	contours, _ = cv2.findContours( binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE )
	print( "No.     Area      Centroid (x, y)   Compactness   Circularity" )
	for i, c in enumerate( contours, 1 ):
		area, ( cx, cy ), compactness, circularity = shape_features( binary, c )
		print( f"{i:<4}{area:>8}   ({cx:7.1f}, {cy:7.1f})   {compactness:11.3f}   {circularity:11.3f}" )

	cv2.imshow( "Original Image", img )
	cv2.waitKey( 0 )
	cv2.destroyAllWindows( )

if __name__ == "__main__":
	main( )
