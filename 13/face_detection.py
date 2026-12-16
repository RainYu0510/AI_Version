# 臉部偵測：Haar 特徵 + 積分影像 + AdaBoost 串接分類器（haarcascade_frontalface_default.xml）
import sys
import cv2

def main( ):
	filename = sys.argv[ 1 ] if len( sys.argv ) > 1 else "Anchor.bmp"
	img1 = cv2.imread( filename, -1 )
	if img1.ndim == 2:
		img1 = cv2.cvtColor( img1, cv2.COLOR_GRAY2BGR )
	gray = cv2.cvtColor( img1, cv2.COLOR_BGR2GRAY )

	face_cascade = cv2.CascadeClassifier( "haarcascade_frontalface_default.xml" )
	faces = face_cascade.detectMultiScale( gray, scaleFactor = 1.1, minNeighbors = 5 )

	img2 = img1.copy( )
	for ( x, y, w, h ) in faces:
		cv2.rectangle( img2, ( x, y ), ( x + w, y + h ), ( 0, 255, 0 ), 2 )

	cv2.imshow( "Original Image", img1 )
	cv2.imshow( "Face Detection", img2 )
	cv2.waitKey( 0 )
	cv2.destroyAllWindows( )

if __name__ == "__main__":
	main( )
