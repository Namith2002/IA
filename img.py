import cv2
import numpy as np
import matplotlib.pyplot as plt
import os
from datetime import datetime

def display_images(images, titles, rows=0, cols=0, figsize=(15, 10)):
    """
    Display multiple images with their titles
    """
    if rows == 0 and cols == 0:
        rows = 1
        cols = len(images)
    
    fig, axes = plt.subplots(rows, cols, figsize=figsize)
    
    if rows == 1 and cols == 1:
        axes.imshow(cv2.cvtColor(images[0], cv2.COLOR_BGR2RGB))
        axes.set_title(titles[0])
        axes.axis('off')
    elif rows == 1 or cols == 1:
        for i, (img, title) in enumerate(zip(images, titles)):
            if len(img.shape) == 2:  # Grayscale image
                axes[i].imshow(img, cmap='gray')
            else:  # Color image
                axes[i].imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            axes[i].set_title(title)
            axes[i].axis('off')
    else:
        idx = 0
        for i in range(rows):
            for j in range(cols):
                if idx < len(images):
                    if len(images[idx].shape) == 2:  # Grayscale image
                        axes[i, j].imshow(images[idx], cmap='gray')
                    else:  # Color image
                        axes[i, j].imshow(cv2.cvtColor(images[idx], cv2.COLOR_BGR2RGB))
                    axes[i, j].set_title(titles[idx])
                    axes[i, j].axis('off')
                    idx += 1
    
    plt.tight_layout()
    plt.show()

def load_image(image_path):
    """Load an image from path"""
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Could not load image from {image_path}")
    return img

def resize_image(image, width=None, height=None):
    """Resize image to specified width and height"""
    if width and height:
        return cv2.resize(image, (width, height))
    elif width:
        ratio = width / image.shape[1]
        return cv2.resize(image, (width, int(image.shape[0] * ratio)))
    elif height:
        ratio = height / image.shape[0]
        return cv2.resize(image, (int(image.shape[1] * ratio), height))
    else:
        return image

def convert_to_grayscale(image):
    """Convert image to grayscale"""
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

def apply_blur(image, kernel_size=5):
    """Apply Gaussian blur to image"""
    return cv2.GaussianBlur(image, (kernel_size, kernel_size), 0)

def apply_median_blur(image, kernel_size=5):
    """Apply median blur to image"""
    return cv2.medianBlur(image, kernel_size)

def apply_bilateral_filter(image, d=9, sigma_color=75, sigma_space=75):
    """Apply bilateral filter to image (edge-preserving noise reduction)"""
    return cv2.bilateralFilter(image, d, sigma_color, sigma_space)

def adjust_brightness_contrast(image, brightness=0, contrast=0):
    """
    Adjust brightness and contrast of an image
    brightness: [-100, 100]
    contrast: [-100, 100]
    """
    brightness = int(brightness * 255 / 100)
    contrast = int((contrast + 100) / 100)
    
    if brightness != 0:
        if brightness > 0:
            shadow = brightness
            highlight = 255
        else:
            shadow = 0
            highlight = 255 + brightness
        alpha_b = (highlight - shadow) / 255
        gamma_b = shadow
        
        result = cv2.addWeighted(image, alpha_b, image, 0, gamma_b)
    else:
        result = image.copy()
    
    if contrast != 1:
        f = 131 * (contrast + 127) / (127 * (131 - contrast))
        alpha_c = f
        gamma_c = 127 * (1 - f)
        
        result = cv2.addWeighted(result, alpha_c, result, 0, gamma_c)
    
    return result

def sharpen_image(image):
    """Sharpen an image using kernel"""
    kernel = np.array([[-1, -1, -1],
                       [-1,  9, -1],
                       [-1, -1, -1]])
    return cv2.filter2D(image, -1, kernel)

def edge_detection(image, low_threshold=50, high_threshold=150):
    """Detect edges in an image using Canny edge detector"""
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image
    return cv2.Canny(gray, low_threshold, high_threshold)

def rotate_image(image, angle, center=None, scale=1.0):
    """Rotate image by the specified angle"""
    (h, w) = image.shape[:2]
    if center is None:
        center = (w // 2, h // 2)
    
    # Get the rotation matrix
    rotation_matrix = cv2.getRotationMatrix2D(center, angle, scale)
    
    # Calculate the new bounding dimensions of the image
    abs_cos = abs(rotation_matrix[0, 0])
    abs_sin = abs(rotation_matrix[0, 1])
    
    new_w = int(h * abs_sin + w * abs_cos)
    new_h = int(h * abs_cos + w * abs_sin)
    
    # Adjust the rotation matrix to take into account the translation
    rotation_matrix[0, 2] += (new_w / 2) - center[0]
    rotation_matrix[1, 2] += (new_h / 2) - center[1]
    
    # Perform the rotation and return the image
    return cv2.warpAffine(image, rotation_matrix, (new_w, new_h))

def crop_image(image, x, y, width, height):
    """Crop image to specified region"""
    return image[y:y+height, x:x+width]

def adjust_saturation(image, saturation_factor=1.5):
    """Adjust the saturation of an image"""
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV).astype("float32")
    
    # Scale the saturation channel
    (h, s, v) = cv2.split(hsv)
    s = s * saturation_factor
    s = np.clip(s, 0, 255)
    
    # Merge the channels back together and convert back to BGR
    hsv = cv2.merge([h, s, v])
    return cv2.cvtColor(hsv.astype("uint8"), cv2.COLOR_HSV2BGR)

def apply_sepia(image):
    """Apply sepia filter to image"""
    sepia_kernel = np.array([
        [0.272, 0.534, 0.131],
        [0.349, 0.686, 0.168],
        [0.393, 0.769, 0.189]
    ])
    
    sepia = cv2.transform(image, sepia_kernel)
    
    return np.clip(sepia, 0, 255).astype(np.uint8)

def apply_emboss(image):
    """Apply emboss effect to image"""
    kernel = np.array([[-2, -1, 0],
                       [-1,  1, 1],
                       [ 0,  1, 2]])
    
    emboss = cv2.filter2D(image, -1, kernel)
    return emboss

def apply_sketch(image):
    """Apply sketch effect to image"""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    # Invert the grayscale image
    inverted = 255 - gray
    
    # Apply Gaussian blur
    blurred = cv2.GaussianBlur(inverted, (21, 21), 0)
    
    # Invert the blurred image
    inverted_blurred = 255 - blurred
    
    # Create the pencil sketch image
    sketch = cv2.divide(gray, inverted_blurred, scale=256.0)
    
    return sketch

def histogram_equalization(image):
    """Apply histogram equalization to improve contrast"""
    if len(image.shape) == 3:
        # Convert to YUV color space
        img_yuv = cv2.cvtColor(image, cv2.COLOR_BGR2YUV)
        
        # Apply histogram equalization to the Y channel
        img_yuv[:,:,0] = cv2.equalizeHist(img_yuv[:,:,0])
        
        # Convert back to BGR color space
        return cv2.cvtColor(img_yuv, cv2.COLOR_YUV2BGR)
    else:
        # For grayscale images
        return cv2.equalizeHist(image)

def apply_vignette(image, amount=1.0):
    """Apply vignette effect to image"""
    height, width = image.shape[:2]
    
    # Generate a mask that is black at the edges and white in the center
    x = np.linspace(-1, 1, width)
    y = np.linspace(-1, 1, height)
    
    x_grid, y_grid = np.meshgrid(x, y)
    radius = np.sqrt(x_grid**2 + y_grid**2)
    
    # Normalize the radius values to [0, 1]
    radius = radius / np.max(radius)
    
    # Apply the vignette effect
    mask = 1 - amount * radius
    mask = np.clip(mask, 0, 1)
    
    # Reshape the mask to match the image dimensions
    if len(image.shape) == 3:
        mask = np.dstack([mask] * 3)
    
    # Apply the mask to the image
    vignette = (image * mask).astype(np.uint8)
    
    return vignette

def create_output_directory():
    """Create an output directory for saving processed images"""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = f"processed_images_{timestamp}"
    
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        print(f"Created output directory: {output_dir}")
    
    return output_dir

def save_image(image, output_dir, filename):
    """Save image to the output directory"""
    output_path = os.path.join(output_dir, filename)
    
    # Convert grayscale image to BGR if needed for saving
    if len(image.shape) == 2:
        save_img = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    else:
        save_img = image.copy()
    
    success = cv2.imwrite(output_path, save_img)
    
    if success:
        print(f"Saved: {output_path}")
    else:
        print(f"Failed to save: {output_path}")
    
    return success

if __name__ == "__main__":
    # Replace this with your image path
    image_path = "image.jpg"
    
    try:
        # Create output directory
        output_dir = create_output_directory()
        
        # Load the image
        original = load_image(image_path)
        
        # Get file name without extension for saving processed images
        base_filename = os.path.splitext(os.path.basename(image_path))[0]
        
        # Resize for display purposes
        original = resize_image(original, width=800)
        save_image(original, output_dir, f"{base_filename}_original.jpg")
        
        # Apply various transformations
        gray = convert_to_grayscale(original)
        save_image(gray, output_dir, f"{base_filename}_grayscale.jpg")
        
        blurred = apply_blur(original, kernel_size=11)
        save_image(blurred, output_dir, f"{base_filename}_gaussian_blur.jpg")
        
        median_blurred = apply_median_blur(original, kernel_size=5)
        save_image(median_blurred, output_dir, f"{base_filename}_median_blur.jpg")
        
        bilateral = apply_bilateral_filter(original)
        save_image(bilateral, output_dir, f"{base_filename}_bilateral.jpg")
        
        brightened = adjust_brightness_contrast(original, brightness=20, contrast=20)
        save_image(brightened, output_dir, f"{base_filename}_brightened.jpg")
        
        sharpened = sharpen_image(original)
        save_image(sharpened, output_dir, f"{base_filename}_sharpened.jpg")
        
        edges = edge_detection(original)
        save_image(edges, output_dir, f"{base_filename}_edges.jpg")
        
        rotated_right = rotate_image(original, -45)  # Negative angle for clockwise rotation
        save_image(rotated_right, output_dir, f"{base_filename}_rotated_right.jpg")
        
        rotated_left = rotate_image(original, 45)   # Positive angle for counter-clockwise rotation
        save_image(rotated_left, output_dir, f"{base_filename}_rotated_left.jpg")
        
        # Crop the center region of the image
        h, w = original.shape[:2]
        center_x, center_y = w // 2, h // 2
        crop_width, crop_height = w // 2, h // 2
        cropped = crop_image(original, 
                             center_x - crop_width // 2, 
                             center_y - crop_height // 2, 
                             crop_width, 
                             crop_height)
        save_image(cropped, output_dir, f"{base_filename}_cropped.jpg")
        
        saturated = adjust_saturation(original, 2.0)
        save_image(saturated, output_dir, f"{base_filename}_saturated.jpg")
        
        sepia = apply_sepia(original)
        save_image(sepia, output_dir, f"{base_filename}_sepia.jpg")
        
        embossed = apply_emboss(original)
        save_image(embossed, output_dir, f"{base_filename}_embossed.jpg")
        
        sketch = apply_sketch(original)
        save_image(sketch, output_dir, f"{base_filename}_sketch.jpg")
        
        equalized = histogram_equalization(original)
        save_image(equalized, output_dir, f"{base_filename}_equalized.jpg")
        
        vignette = apply_vignette(original, 0.8)
        save_image(vignette, output_dir, f"{base_filename}_vignette.jpg")
        
        print(f"\nSuccessfully saved all processed images to {output_dir}/")
        
        # Display the results
        display_images(
            [original, gray, blurred, median_blurred, bilateral],
            ["Original", "Grayscale", "Gaussian Blur", "Median Blur", "Bilateral Filter"],
            1, 5
        )
        
        display_images(
            [brightened, sharpened, edges, rotated_right, rotated_left],
            ["Brightened & Contrast", "Sharpened", "Edge Detection", "Rotated Right (45°)", "Rotated Left (45°)"],
            1, 5
        )
        
        display_images(
            [cropped, saturated, sepia, embossed, sketch],
            ["Cropped", "Increased Saturation", "Sepia Effect", "Emboss Effect", "Sketch Effect"],
            1, 5
        )
        
        display_images(
            [equalized, vignette],
            ["Histogram Equalization", "Vignette Effect"],
            1, 2
        )
        
    except Exception as e:
        print(f"Error: {e}")