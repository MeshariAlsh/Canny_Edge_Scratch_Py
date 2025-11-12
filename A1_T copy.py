import numpy as np
import cv2
from IPython.display import display, Image
from matplotlib import pyplot as plt
import time

class parameters:

    def __init__ (self,high_threshold_percent= 0.3, low_threshold_percent= 0.2, kernel_size_normal= (5, 5), kernel_size_sobel= 3, sigma_X= 1, sigma_Y= 0):

        self.kernel_blur = kernel_size_normal
        self.kernel_sobel = kernel_size_sobel
        self.high_ratio = high_threshold_percent
        self.low_ratio = low_threshold_percent
        self.sigma_x = sigma_X
        self.sigma_y = sigma_Y

def quantitative_result(blur, canny_edge_scratch):
    """Calculates the similiarity percentage between Scratch Canny and OpenCv Canny"""
    opencv_canny_edge = cv2.Canny(blur, 100, 200) 

    edges_opencv = np.sum(opencv_canny_edge == 255)
    edges_scratch = np.sum(canny_edge_scratch == 255)

    differnece = (edges_opencv - edges_scratch) 
    ratio = differnece / edges_opencv
    comparison_percentage = abs(ratio) * 100

    print(f"Edge count difference vs OpenCV: {comparison_percentage:.3f}%")


def display_results(image,canny_edge_scratch, blur):
    """Displays resulted image of the canny_edge_scratch function
       and the builtin canny function from OpenCV. Side by side comparisons"""
    start = time.time()
    opencv_canny_edge = cv2.Canny(blur, 100, 200) 
    print(f"OpenCV Canny edge time: {time.time() - start:.3f}s \n")

    plt.subplot(221), plt.imshow(image, cmap='gray'), plt.title("Original")
    plt.xticks([]), plt.yticks([])
    plt.subplot(222),plt.imshow(blur, cmap='gray'),plt.title('GaussianBlur')
    plt.xticks([]), plt.yticks([])
    plt.subplot(223),plt.imshow(opencv_canny_edge, cmap='gray'),plt.title('Canny Edge OpenCV')
    plt.xticks([]), plt.yticks([])
    plt.subplot(224),plt.imshow(canny_edge_scratch, cmap='gray'),plt.title('Canny Edge Reimplementation')
    plt.xticks([]), plt.yticks([])
    plt.show()


def canny_edge_scratch(param, image):
    """"""
    # Step 1: Noise Reduction
    blur = cv2.GaussianBlur(image, param.kernel_blur, param.sigma_x, param.sigma_y)

    # Step 2: Gradient Calculation
    sobelx = cv2.Sobel(blur,cv2.CV_64F,1,0,ksize=param.kernel_sobel)
    sobely = cv2.Sobel(blur,cv2.CV_64F,0,1,ksize=param.kernel_sobel)

    # Calculating the magnitude and normalize them in between 0 and 255 for pixel colour values 
    gradient_magnitude = np.sqrt(sobelx**2 + sobely**2) 
    gradient_magnitude = cv2.normalize(gradient_magnitude, None, 0, 255, cv2.NORM_MINMAX)

    #print(f"Gradient Magnitude: {gradient_magnitude}") uncomment to get value

    # Calculating the direction of change and warpping them to around 180 to take into account all degree cases
    gradient_direction = np.arctan2(sobely, sobelx) * (180.0 / np.pi)
    gradient_direction = np.abs(gradient_direction) % 180

    #print(f"Gradient Direction: {gradient_direction}") uncomment to get value

    # Step 3: Non-Maximum Suppression
    row, column = gradient_magnitude.shape
    non_maximum_suppression = np.zeros((row,column)) 

    for i in range(1, row-1):
        for j in range(1, column-1):
            angle = gradient_direction[i][j]
            current = gradient_magnitude[i][j]

            if (0 <= angle < 22.5):
                neighbour_one = gradient_magnitude[i][j+1] 
                neighbour_two =gradient_magnitude[i][j-1]

            elif (22.5 <=  angle < 67.5):
                neighbour_one = gradient_magnitude[i-1][j+1] 
                neighbour_two = gradient_magnitude[i+1][j-1]

            elif (67.5 <=  angle < 112.5):
                neighbour_one = gradient_magnitude[i+1][j] 
                neighbour_two = gradient_magnitude[i-1][j]

            elif (112.5<=  angle < 157.5):
                neighbour_one = gradient_magnitude[i-1][j-1] 
                neighbour_two = gradient_magnitude[i+1][j+1]

            # For the horizontal cases between 157.5 and 180 degrees 
            else:
                neighbour_one = gradient_magnitude[i][j+1] 
                neighbour_two = gradient_magnitude[i][j-1]
        
            # compare here
            if (current > neighbour_one) and (current > neighbour_two):
                non_maximum_suppression[i][j] = current
            else:
                non_maximum_suppression[i][j] = 0

    # Step 4: Double Thresholding
    row, column = non_maximum_suppression.shape
    double_thresholding = np.zeros((row,column)) 
    strong_edge = 255
    weak_edge = 75

    high_threshold = param.high_ratio * np.max(non_maximum_suppression)
    low_threshold = param.low_ratio * high_threshold

    for i in range(1, row-1):
        for j in range(1, column-1):
            current = non_maximum_suppression[i][j] # For scaler comparisons 

            if (current >= high_threshold):
                double_thresholding[i][j] = strong_edge
            elif ( low_threshold <= current < high_threshold):
                double_thresholding[i][j] = weak_edge
            else:
                 double_thresholding[i][j] = 0 

    # Step 5: Hysteresis Thresholding
    row, column = double_thresholding.shape
    hysteresis_thresholding = np.zeros((row,column)) 

    for i in range(1, row-1):
        for j in range(1, column-1):

            if (double_thresholding[i][j+1] == strong_edge) or (double_thresholding[i][j-1] == strong_edge):
                hysteresis_thresholding[i][j] = strong_edge

            elif (double_thresholding[i-1][j+1] == strong_edge) or (double_thresholding[i+1][j-1] == strong_edge):
                hysteresis_thresholding[i][j] = strong_edge

            elif (double_thresholding[i+1][j]  == strong_edge) or (double_thresholding[i-1][j] == strong_edge):
                hysteresis_thresholding[i][j] = strong_edge

            elif (double_thresholding[i-1][j-1]  == strong_edge) or (double_thresholding[i+1][j+1] == strong_edge):
                hysteresis_thresholding[i][j] = strong_edge

            # Not a neighbour to strong edge
            else:
                hysteresis_thresholding[i][j] = 0

    # Preparing image results
    canny_edge_img_scratch = hysteresis_thresholding.copy()

    # Display results
    display_results(image, canny_edge_img_scratch, blur)

    # Get pixel percentage overlap between different canny versions

    quantitative_result(blur, canny_edge_img_scratch)

def main ():

    # Read an image from the Drive
    image = cv2.imread('../Tutorial/Queen.jpg', cv2.IMREAD_GRAYSCALE)  
    test_default =  parameters() # Default class values
    #test_threshold =  parameters(0.5, 0.2) # Threshold testing
    #test_filters =  parameters(0.3, 0.2, kernel_size_normal= (3, 3), kernel_size_sobel= 5) 
    #test_threshold_filters =  parameters(0.3, 0.2, sigma_X= 0.8, sigma_Y= 0) 

    start = time.time() # To get runtime measurement
    canny_edge_scratch(test_default, image)
    print(f"Scratch Canny edge time: {time.time() - start:.3f}s \n")


    # add display function for all test results using matplotlib


if __name__ == "__main__":
    main()


