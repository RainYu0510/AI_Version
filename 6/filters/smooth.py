import cv2

# 1. Smooth filter（去除雜訊）：m x m 中值濾波，m = 3, 5, 7
#    取周圍 m x m 格的中位數
#    椒鹽雜訊是極端值（0 或 255），排序後不會被選為中位數，所以能整個去掉
def median_filtering( f, m ):
	return cv2.medianBlur( f, m )
