#!/usr/bin/env python3
"""
Image Processing Utility

A comprehensive toolkit for various image processing operations including:
- Basic operations: resize, crop, rotate, flip
- Color transformations: grayscale, sepia, negative, color balance
- Enhancement: brightness, contrast, sharpness, saturation
- Filters: blur, edge detection, emboss, etc.
- Special effects: vignette, vintage, watermark, etc.
"""

import os
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter, ImageOps, ImageDraw, ImageFont
from matplotlib import pyplot as plt

class ImageProcessor:
    def __init__(self, image_path=None):
        """Initialize with an optional image path."""
        self.image = None
        if image_path:
            self.load_image(image_path)
            
    def load_image(self, image_path):
        """Load an image from the specified path."""
        try:
            self.image = Image.open(image_path)
            print(f"Image loaded successfully: {image_path}")
            print(f"Format: {self.image.format}, Size: {self.image.size}, Mode: {self.image.mode}")
            return True
        except Exception as e:
            print(f"Error loading image: {e}")
            return False
    
    def save_image(self, output_path, quality=95):
        """Save the processed image to the specified path."""
        if self.image:
            try:
                directory = os.path.dirname(output_path)
                if directory and not os.path.exists(directory):
                    os.makedirs(directory)
                
                self.image.save(output_path, quality=quality)
                print(f"Image saved successfully: {output_path}")
                return True
            except Exception as e:
                print(f"Error saving image: {e}")
                return False
        else:
            print("No image to save.")
            return False
    
    def show_image(self, title="Image"):
        """Display the image using matplotlib."""
        if self.image:
            plt.figure(figsize=(10, 8))
            plt.imshow(np.array(self.image))
            plt.title(title)
            plt.axis('off')
            plt.show()
        else:
            print("No image to display.")
    
    def get_image_info(self):
        """Return information about the loaded image."""
        if self.image:
            return {
                "format": self.image.format,
                "size": self.image.size,
                "width": self.image.width,
                "height": self.image.height,
                "mode": self.image.mode
            }
        return None
    
    # Basic Operations
    
    def resize(self, width=None, height=None, percent=None, maintain_aspect=True):
        """
        Resize the image based on specified dimensions or percentage.
        
        Args:
            width (int): New width
            height (int): New height
            percent (float): Resize percentage (e.g., 0.5 for 50%)
            maintain_aspect (bool): Maintain aspect ratio
        """
        if not self.image:
            print("No image loaded.")
            return False
            
        try:
            if percent:
                width = int(self.image.width * percent)
                height = int(self.image.height * percent)
            elif width and height:
                # Use provided dimensions
                pass
            elif width:
                if maintain_aspect:
                    ratio = width / self.image.width
                    height = int(self.image.height * ratio)
                else:
                    height = self.image.height
            elif height:
                if maintain_aspect:
                    ratio = height / self.image.height
                    width = int(self.image.width * ratio)
                else:
                    width = self.image.width
            else:
                print("No resize parameters provided.")
                return False
                
            self.image = self.image.resize((width, height), Image.LANCZOS)
            print(f"Image resized to {width}x{height}")
            return True
        except Exception as e:
            print(f"Error resizing image: {e}")
            return False
    
    def crop(self, left, top, right, bottom):
        """
        Crop the image to the specified rectangle.
        
        Args:
            left (int): Left coordinate
            top (int): Top coordinate
            right (int): Right coordinate
            bottom (int): Bottom coordinate
        """
        if not self.image:
            print("No image loaded.")
            return False
            
        try:
            self.image = self.image.crop((left, top, right, bottom))
            print(f"Image cropped to coordinates ({left}, {top}, {right}, {bottom})")
            return True
        except Exception as e:
            print(f"Error cropping image: {e}")
            return False
    
    def rotate(self, angle, expand=True, fillcolor=(255, 255, 255)):
        """
        Rotate the image by the specified angle.
        
        Args:
            angle (float): Rotation angle in degrees
            expand (bool): Whether to expand the output image to fit rotated content
            fillcolor (tuple): RGB fill color for areas outside the rotated image
        """
        if not self.image:
            print("No image loaded.")
            return False
            
        try:
            self.image = self.image.rotate(angle, expand=expand, fillcolor=fillcolor, resample=Image.BICUBIC)
            print(f"Image rotated by {angle} degrees")
            return True
        except Exception as e:
            print(f"Error rotating image: {e}")
            return False
    
    def flip_horizontal(self):
        """Flip the image horizontally (left to right)."""
        if not self.image:
            print("No image loaded.")
            return False
            
        try:
            self.image = self.image.transpose(Image.FLIP_LEFT_RIGHT)
            print("Image flipped horizontally")
            return True
        except Exception as e:
            print(f"Error flipping image horizontally: {e}")
            return False
    
    def flip_vertical(self):
        """Flip the image vertically (top to bottom)."""
        if not self.image:
            print("No image loaded.")
            return False
            
        try:
            self.image = self.image.transpose(Image.FLIP_TOP_BOTTOM)
            print("Image flipped vertically")
            return True
        except Exception as e:
            print(f"Error flipping image vertically: {e}")
            return False
    
    # Color Transformations
    
    def convert_to_grayscale(self):
        """Convert the image to grayscale."""
        if not self.image:
            print("No image loaded.")
            return False
            
        try:
            self.image = self.image.convert("L")
            print("Image converted to grayscale")
            return True
        except Exception as e:
            print(f"Error converting to grayscale: {e}")
            return False
    
    def convert_to_sepia(self):
        """Apply sepia tone filter to the image."""
        if not self.image:
            print("No image loaded.")
            return False
            
        try:
            # Convert to grayscale first
            grayscale = self.image.convert("L")
            
            # Apply sepia effect
            sepia = Image.new("RGB", grayscale.size)
            for x in range(grayscale.width):
                for y in range(grayscale.height):
                    gray_pixel = grayscale.getpixel((x, y))
                    r = min(int(gray_pixel * 1.0), 255)
                    g = min(int(gray_pixel * 0.79), 255)
                    b = min(int(gray_pixel * 0.6), 255)
                    sepia.putpixel((x, y), (r, g, b))
            
            self.image = sepia
            print("Sepia tone applied")
            return True
        except Exception as e:
            print(f"Error applying sepia: {e}")
            return False
    
    def convert_to_negative(self):
        """Convert the image to negative/inverted colors."""
        if not self.image:
            print("No image loaded.")
            return False
            
        try:
            self.image = ImageOps.invert(self.image.convert("RGB"))
            print("Image converted to negative")
            return True
        except Exception as e:
            print(f"Error converting to negative: {e}")
            return False
    
    def adjust_rgb_channels(self, r_factor=1.0, g_factor=1.0, b_factor=1.0):
        """
        Adjust individual RGB channels.
        
        Args:
            r_factor (float): Multiplier for red channel
            g_factor (float): Multiplier for green channel
            b_factor (float): Multiplier for blue channel
        """
        if not self.image:
            print("No image loaded.")
            return False
            
        try:
            # Ensure image is in RGB mode
            img_rgb = self.image.convert("RGB")
            
            # Split into channels
            r, g, b = img_rgb.split()
            
            # Adjust each channel
            r = r.point(lambda i: min(255, int(i * r_factor)))
            g = g.point(lambda i: min(255, int(i * g_factor)))
            b = b.point(lambda i: min(255, int(i * b_factor)))
            
            # Merge channels back
            self.image = Image.merge("RGB", (r, g, b))
            print(f"RGB channels adjusted: R({r_factor}), G({g_factor}), B({b_factor})")
            return True
        except Exception as e:
            print(f"Error adjusting RGB channels: {e}")
            return False
    
    # Enhancement Operations
    
    def adjust_brightness(self, factor=1.0):
        """
        Adjust the brightness of the image.
        
        Args:
            factor (float): Brightness factor (0.0-dark, 1.0-original, 2.0-bright)
        """
        if not self.image:
            print("No image loaded.")
            return False
            
        try:
            enhancer = ImageEnhance.Brightness(self.image)
            self.image = enhancer.enhance(factor)
            print(f"Brightness adjusted by factor {factor}")
            return True
        except Exception as e:
            print(f"Error adjusting brightness: {e}")
            return False
    
    def adjust_contrast(self, factor=1.0):
        """
        Adjust the contrast of the image.
        
        Args:
            factor (float): Contrast factor (0.0-low, 1.0-original, 2.0-high)
        """
        if not self.image:
            print("No image loaded.")
            return False
            
        try:
            enhancer = ImageEnhance.Contrast(self.image)
            self.image = enhancer.enhance(factor)
            print(f"Contrast adjusted by factor {factor}")
            return True
        except Exception as e:
            print(f"Error adjusting contrast: {e}")
            return False
    
    def adjust_sharpness(self, factor=1.0):
        """
        Adjust the sharpness of the image.
        
        Args:
            factor (float): Sharpness factor (0.0-blurry, 1.0-original, 2.0-sharp)
        """
        if not self.image:
            print("No image loaded.")
            return False
            
        try:
            enhancer = ImageEnhance.Sharpness(self.image)
            self.image = enhancer.enhance(factor)
            print(f"Sharpness adjusted by factor {factor}")
            return True
        except Exception as e:
            print(f"Error adjusting sharpness: {e}")
            return False
    
    def adjust_saturation(self, factor=1.0):
        """
        Adjust the color saturation of the image.
        
        Args:
            factor (float): Saturation factor (0.0-B&W, 1.0-original, 2.0-saturated)
        """
        if not self.image:
            print("No image loaded.")
            return False
            
        try:
            enhancer = ImageEnhance.Color(self.image)
            self.image = enhancer.enhance(factor)
            print(f"Saturation adjusted by factor {factor}")
            return True
        except Exception as e:
            print(f"Error adjusting saturation: {e}")
            return False
    
    # Filter Operations
    
    def apply_blur(self, radius=2):
        """
        Apply Gaussian blur to the image.
        
        Args:
            radius (int): Blur radius (higher values increase blur)
        """
        if not self.image:
            print("No image loaded.")
            return False
            
        try:
            self.image = self.image.filter(ImageFilter.GaussianBlur(radius))
            print(f"Gaussian blur applied with radius {radius}")
            return True
        except Exception as e:
            print(f"Error applying blur: {e}")
            return False
    
    def apply_box_blur(self, radius=2):
        """
        Apply box blur to the image.
        
        Args:
            radius (int): Blur box size
        """
        if not self.image:
            print("No image loaded.")
            return False
            
        try:
            self.image = self.image.filter(ImageFilter.BoxBlur(radius))
            print(f"Box blur applied with radius {radius}")
            return True
        except Exception as e:
            print(f"Error applying box blur: {e}")
            return False
    
    def apply_edge_detection(self):
        """Apply edge detection filter to the image."""
        if not self.image:
            print("No image loaded.")
            return False
            
        try:
            self.image = self.image.filter(ImageFilter.FIND_EDGES)
            print("Edge detection applied")
            return True
        except Exception as e:
            print(f"Error applying edge detection: {e}")
            return False
    
    def apply_emboss(self):
        """Apply emboss filter to the image."""
        if not self.image:
            print("No image loaded.")
            return False
            
        try:
            self.image = self.image.filter(ImageFilter.EMBOSS)
            print("Emboss filter applied")
            return True
        except Exception as e:
            print(f"Error applying emboss filter: {e}")
            return False
    
    def apply_sharpen(self):
        """Apply sharpen filter to the image."""
        if not self.image:
            print("No image loaded.")
            return False
            
        try:
            self.image = self.image.filter(ImageFilter.SHARPEN)
            print("Sharpen filter applied")
            return True
        except Exception as e:
            print(f"Error applying sharpen filter: {e}")
            return False
    
    def apply_contour(self):
        """Apply contour filter to the image."""
        if not self.image:
            print("No image loaded.")
            return False
            
        try:
            self.image = self.image.filter(ImageFilter.CONTOUR)
            print("Contour filter applied")
            return True
        except Exception as e:
            print(f"Error applying contour filter: {e}")
            return False
    
    def apply_smooth(self):
        """Apply smooth filter to the image."""
        if not self.image:
            print("No image loaded.")
            return False
            
        try:
            self.image = self.image.filter(ImageFilter.SMOOTH)
            print("Smooth filter applied")
            return True
        except Exception as e:
            print(f"Error applying smooth filter: {e}")
            return False
    
    def apply_custom_filter(self, kernel):
        """
        Apply a custom kernel filter to the image.
        
        Args:
            kernel: A 3x3 or 5x5 kernel as a list of lists
        """
        if not self.image:
            print("No image loaded.")
            return False
            
        try:
            custom_filter = ImageFilter.Kernel(
                size=tuple([len(kernel)]*2),
                kernel=sum(kernel, []),
                scale=sum(sum(row) for row in kernel) or 1
            )
            self.image = self.image.filter(custom_filter)
            print("Custom filter applied")
            return True
        except Exception as e:
            print(f"Error applying custom filter: {e}")
            return False
    
    # Special Effects
    
    def apply_vignette(self, color=(0, 0, 0), strength=0.5):
        """
        Apply vignette effect (darkened corners).
        
        Args:
            color (tuple): RGB color of the vignette
            strength (float): Strength of the vignette effect (0.0-1.0)
        """
        if not self.image:
            print("No image loaded.")
            return False
            
        try:
            # Create a radial gradient
            width, height = self.image.size
            center_x, center_y = width // 2, height // 2
            radius = min(width, height) // 2
            
            # Create a transparent overlay for the vignette
            overlay = Image.new('RGBA', self.image.size, (0, 0, 0, 0))
            draw = ImageDraw.Draw(overlay)
            
            for r in range(radius, int(radius * (1 + strength)), 1):
                opacity = int(255 * (1 - (r - radius) / (radius * strength)))
                if opacity <= 0:
                    break
                draw.ellipse(
                    (center_x - r, center_y - r, center_x + r, center_y + r),
                    outline=(color[0], color[1], color[2], opacity)
                )
            
            # Convert original image to RGBA if it's not already
            if self.image.mode != 'RGBA':
                self.image = self.image.convert('RGBA')
            
            # Composite the images
            self.image = Image.alpha_composite(self.image, overlay).convert('RGB')
            print("Vignette effect applied")
            return True
        except Exception as e:
            print(f"Error applying vignette: {e}")
            return False
    
    def apply_vintage_effect(self):
        """Apply a vintage/retro effect to the image."""
        if not self.image:
            print("No image loaded.")
            return False
            
        try:
            # Increase the warmth (red and yellow tones)
            self.adjust_rgb_channels(r_factor=1.1, g_factor=1.0, b_factor=0.9)
            
            # Add sepia tone with slight fade
            r, g, b = self.image.split()
            r = r.point(lambda i: min(255, int(i * 1.0)))
            g = g.point(lambda i: min(255, int(i * 0.85)))
            b = b.point(lambda i: min(255, int(i * 0.7)))
            self.image = Image.merge("RGB", (r, g, b))
            
            # Reduce contrast slightly
            self.adjust_contrast(0.9)
            
            # Apply slight vignette
            self.apply_vignette(strength=0.3)
            
            print("Vintage effect applied")
            return True
        except Exception as e:
            print(f"Error applying vintage effect: {e}")
            return False
    
    def add_watermark(self, text, position=None, color=(200, 200, 200, 128), size=None):
        """
        Add a text watermark to the image.
        
        Args:
            text (str): Watermark text
            position (tuple): Position (x, y) to place the watermark. If None, centered.
            color (tuple): RGBA color of the watermark
            size (int): Font size for the watermark text. If None, auto-scaled.
        """
        if not self.image:
            print("No image loaded.")
            return False
            
        try:
            # Convert to RGBA to support transparency
            if self.image.mode != 'RGBA':
                self.image = self.image.convert('RGBA')
            
            # Create a transparent overlay
            overlay = Image.new('RGBA', self.image.size, (0, 0, 0, 0))
            draw = ImageDraw.Draw(overlay)
            
            # Calculate font size if not provided
            if not size:
                size = max(10, min(self.image.width, self.image.height) // 20)
            
            try:
                # Try to use a nice font if available
                font = ImageFont.truetype("arial.ttf", size)
            except IOError:
                # Fall back to default font
                font = ImageFont.load_default()
            
            # Calculate text size and position
            text_width, text_height = draw.textsize(text, font=font)
            
            if not position:
                position = ((self.image.width - text_width) // 2, 
                           (self.image.height - text_height) // 2)
            
            # Draw the text
            draw.text(position, text, font=font, fill=color)
            
            # Composite the overlay onto the image
            self.image = Image.alpha_composite(self.image, overlay)
            
            print(f"Watermark '{text}' added")
            return True
        except Exception as e:
            print(f"Error adding watermark: {e}")
            return False
    
    def add_border(self, width=10, color=(0, 0, 0)):
        """
        Add a border around the image.
        
        Args:
            width (int): Border width in pixels
            color (tuple): RGB color of the border
        """
        if not self.image:
            print("No image loaded.")
            return False
            
        try:
            bordered = ImageOps.expand(self.image, border=width, fill=color)
            self.image = bordered
            print(f"Border added with width {width}")
            return True
        except Exception as e:
            print(f"Error adding border: {e}")
            return False
    
    def apply_shadow(self, offset=(5, 5), shadow_color=(0, 0, 0, 128), iterations=3):
        """
        Add a drop shadow to the image.
        
        Args:
            offset (tuple): Shadow offset (x, y)
            shadow_color (tuple): RGBA color of the shadow
            iterations (int): Blur iterations for the shadow (higher = softer)
        """
        if not self.image:
            print("No image loaded.")
            return False
            
        try:
            # Convert to RGBA if not already
            if self.image.mode != 'RGBA':
                self.image = self.image.convert('RGBA')
            
            # Create alpha mask from the image
            alpha = self.image.split()[3]
            
            # Create shadow layer
            shadow = Image.new('RGBA', self.image.size, (0, 0, 0, 0))
            shadow_alpha = Image.new('L', self.image.size, 0)
            
            # Place the alpha mask on the shadow layer with offset
            shadow_alpha.paste(alpha, offset)
            
            # Blur the shadow layer
            for _ in range(iterations):
                shadow_alpha = shadow_alpha.filter(ImageFilter.BLUR)
            
            # Construct the shadow layer
            shadow.putalpha(shadow_alpha)
            shadow_color = shadow_color[:3] + (shadow_color[3],)  # Ensure proper RGBA
            colored_shadow = Image.new('RGBA', self.image.size, shadow_color)
            colored_shadow.putalpha(shadow_alpha)
            
            # Create a new image with space for the shadow
            new_width = self.image.width + abs(offset[0])
            new_height = self.image.height + abs(offset[1])
            result = Image.new('RGBA', (new_width, new_height), (0, 0, 0, 0))
            
            # Paste shadow first, then original image
            shadow_pos = (max(0, offset[0]), max(0, offset[1]))
            image_pos = (max(0, -offset[0]), max(0, -offset[1]))
            
            result.paste(colored_shadow, shadow_pos, colored_shadow)
            result.paste(self.image, image_pos, self.image)
            
            self.image = result
            print("Shadow effect applied")
            return True
        except Exception as e:
            print(f"Error applying shadow: {e}")
            return False
    
    # Advanced Operations
    
    def auto_enhance(self):
        """Apply automatic enhancement to improve image quality."""
        if not self.image:
            print("No image loaded.")
            return False
            
        try:
            # Auto-contrast
            self.image = ImageOps.autocontrast(self.image)
            
            # Enhance colors slightly
            color_enhancer = ImageEnhance.Color(self.image)
            self.image = color_enhancer.enhance(1.2)
            
            # Enhance sharpness slightly
            sharp_enhancer = ImageEnhance.Sharpness(self.image)
            self.image = sharp_enhancer.enhance(1.3)
            
            print("Auto enhancement applied")
            return True
        except Exception as e:
            print(f"Error applying auto enhancement: {e}")
            return False
    
    def equalize_histogram(self):
        """Apply histogram equalization to enhance contrast."""
        if not self.image:
            print("No image loaded.")
            return False
            
        try:
            if self.image.mode == 'RGB':
                # Convert to LAB color space
                r, g, b = self.image.split()
                r = ImageOps.equalize(r)
                g = ImageOps.equalize(g)
                b = ImageOps.equalize(b)
                self.image = Image.merge('RGB', (r, g, b))
            else:
                self.image = ImageOps.equalize(self.image)
            
            print("Histogram equalization applied")
            return True
        except Exception as e:
            print(f"Error applying histogram equalization: {e}")
            return False
    
    def adjust_gamma(self, gamma=1.0):
        """
        Adjust the gamma of the image.
        
        Args:
            gamma (float): Gamma value (1.0 is neutral)
        """
        if not self.image:
            print("No image loaded.")
            return False
            
        try:
            invGamma = 1.0 / gamma
            table = [int((i / 255.0) ** invGamma * 255) for i in range(256)]
            
            if self.image.mode == 'RGB':
                self.image = self.image.point(lambda i: table[i])
            else:
                self.image = self.image.convert('RGB').point(lambda i: table[i])
            
            print(f"Gamma adjusted to {gamma}")
            return True
        except Exception as e:
            print(f"Error adjusting gamma: {e}")
            return False
    
    def apply_pencil_sketch(self):
        """Create a pencil sketch effect."""
        if not self.image:
            print("No image loaded.")
            return False
            
        try:
            # Convert to grayscale
            gray = self.image.convert('L')
            
            # Invert
            inverted = ImageOps.invert(gray)
            
            # Apply Gaussian blur
            blur = inverted.filter(ImageFilter.GaussianBlur(radius=10))
            
            # Blend using color dodge
            def color_dodge(a, b):
                return min(255, int(a * 256 / (255 - b + 1)))
            
            result = gray.copy()
            width, height = gray.size
            
            for x in range(width):
                for y in range(height):
                    a = gray.getpixel((x, y))
                    b = blur.getpixel((x, y))
                    result.putpixel((x, y), color_dodge(a, b))
            
            self.image = result
            print("Pencil sketch effect applied")
            return True
        except Exception as e:
            print(f"Error applying pencil sketch: {e}")
            return False
    
    def apply_oil_painting(self, radius=4, intensity=10):
        """
        Create an oil painting effect.
        
        Args:
            radius (int): Neighborhood radius
            intensity (int): Quantization level
        """
        if not self.image:
            print("No image loaded.")
            return False
            
        try:
            if self.image.mode != 'RGB':
                self.image = self.image.convert('RGB')
            
            width, height = self.image.size
            result = Image.new('RGB', (width, height))
            
            for y in range(height):
                for x in range(width):
                    # Get neighborhood
                    intensities = {}
                    for ny in range(max(0, y - radius), min(height, y + radius + 1)):
                        for nx in range(max(0, x - radius), min(width, x + radius + 1)):
                            pixel = self.image.getpixel((nx, ny))
                            # Calculate intensity (average of RGB)
                            avg_intensity = sum(pixel) // 3
                            # Quantize
                            quant = (avg_intensity * intensity) // 255
                            
                            if quant in intensities:
                                intensities[quant].append(pixel)
                            else:
                                intensities[quant] = [pixel]
                    
                    # Find most frequent intensity
                    max_count = 0
                    max_intensity = 0
                    for quant, pixels in intensities.items():
                        if len(pixels) > max_count:
                            max_count = len(pixels)
                            max_intensity = quant
                    
                    # Calculate average color for the most frequent intensity
                    avg_r = avg_g = avg_b = 0
                    for r, g, b in intensities[max_intensity]:
                        avg_r += r
                        avg_g += g
                        avg_b += b
                    count = len(intensities[max_intensity])
                    result.putpixel((x, y), (avg_r // count, avg_g // count, avg_b // count))
            
            self.image = result
            print("Oil painting effect applied")
            return True
        except Exception as e:
            print(f"Error applying oil painting effect: {e}")
            return False
    
    # Batch Processing
    
    def process_batch(self, source_dir, output_dir, operations, recursive=False):
        """
        Process multiple images in a directory with the same operations.
        
        Args:
            source_dir (str): Source directory path
            output_dir (str): Output directory path
            operations (list): List of operation functions to apply
            recursive (bool): Whether to process subdirectories
        
        Returns:
            dict: Summary of processed files and any errors
        """
        if not os.path.exists(source_dir):
            print(f"Source directory doesn't exist: {source_dir}")
            return {"success": False, "error": "Source directory not found"}
        
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
            
        results = {
            "processed": 0,
            "errors": 0,
            "skipped": 0,
            "error_files": []
        }
        
        # Get all image files
        image_extensions = ('.jpg', '.jpeg', '.png', '.gif', '.bmp', '.tiff')
        
        if recursive:
            file_list = []
            for root, _, files in os.walk(source_dir):
                for file in files:
                    if file.lower().endswith(image_extensions):
                        file_list.append(os.path.join(root, file))
        else:
            file_list = [os.path.join(source_dir, f) for f in os.listdir(source_dir) 
                        if os.path.isfile(os.path.join(source_dir, f)) 
                        and f.lower().endswith(image_extensions)]
        
        total_files = len(file_list)
        print(f"Found {total_files} image files to process")
        
        # Process each file
        for i, file_path in enumerate(file_list):
            try:
                # Create relative path for output
                rel_path = os.path.relpath(file_path, source_dir)
                output_path = os.path.join(output_dir, rel_path)
                
                # Ensure output directory exists
                output_file_dir = os.path.dirname(output_path)
                if not os.path.exists(output_file_dir):
                    os.makedirs(output_file_dir)
                
                # Load the image
                self.load_image(file_path)
                
                if not self.image:
                    print(f"Skipping file {i+1}/{total_files}: {file_path} - Failed to load")
                    results["skipped"] += 1
                    continue
                
                # Apply all operations
                success = True
                for operation in operations:
                    if not operation():
                        print(f"Error in operation for file: {file_path}")
                        success = False
                        break
                
                if success:
                    # Save the processed image
                    self.save_image(output_path)
                    results["processed"] += 1
                    print(f"Processed file {i+1}/{total_files}: {rel_path}")
                else:
                    results["errors"] += 1
                    results["error_files"].append(file_path)
                    print(f"Failed to process file {i+1}/{total_files}: {rel_path}")
            
            except Exception as e:
                results["errors"] += 1
                results["error_files"].append(file_path)
                print(f"Error processing file {file_path}: {e}")
        
        # Print summary
        print(f"\nBatch processing complete.")
        print(f"Processed: {results['processed']}/{total_files}")
        print(f"Errors: {results['errors']}/{total_files}")
        print(f"Skipped: {results['skipped']}/{total_files}")
        
        return results

# Example usage functions

def example_basic_operations():
    """Example of basic image operations."""
    # Create processor instance and load image
    processor = ImageProcessor("input.jpg")
    
    # Resize the image to 800px width while maintaining aspect ratio
    processor.resize(width=800)
    
    # Crop the image (left, top, right, bottom)
    processor.crop(100, 50, 700, 400)
    
    # Rotate the image by 45 degrees
    processor.rotate(45)
    
    # Save the processed image
    processor.save_image("output_basic.jpg")
    
    # Show the processed image
    processor.show_image("Basic Operations Result")

def example_color_effects():
    """Example of color transformations."""
    processor = ImageProcessor("input.jpg")
    
    # Create multiple variations
    
    # Grayscale
    processor.convert_to_grayscale()
    processor.save_image("output_grayscale.jpg")
    
    # Reload original
    processor.load_image("input.jpg")
    
    # Sepia
    processor.convert_to_sepia()
    processor.save_image("output_sepia.jpg")
    
    # Reload original
    processor.load_image("input.jpg")
    
    # Negative
    processor.convert_to_negative()
    processor.save_image("output_negative.jpg")
    
    # Custom RGB adjustments
    processor.load_image("input.jpg")
    processor.adjust_rgb_channels(1.2, 0.8, 1.0)  # Enhance red, reduce green
    processor.save_image("output_rgb_adjusted.jpg")

def example_enhancement():
    """Example of image enhancement operations."""
    processor = ImageProcessor("input.jpg")
    
    # Auto enhance
    processor.auto_enhance()
    processor.save_image("output_auto_enhanced.jpg")
    
    # Load original and apply specific enhancements
    processor.load_image("input.jpg")
    processor.adjust_brightness(1.2)    # Brighten
    processor.adjust_contrast(1.3)      # Increase contrast
    processor.adjust_sharpness(1.5)     # Sharpen
    processor.save_image("output_enhanced_manual.jpg")
    
    # Histogram equalization
    processor.load_image("input.jpg")
    processor.equalize_histogram()
    processor.save_image("output_equalized.jpg")

def example_filters():
    """Example of filter operations."""
    processor = ImageProcessor("input.jpg")
    
    # Blur
    processor.apply_blur(radius=3)
    processor.save_image("output_blur.jpg")
    
    # Edge detection
    processor.load_image("input.jpg")
    processor.apply_edge_detection()
    processor.save_image("output_edges.jpg")
    
    # Emboss
    processor.load_image("input.jpg")
    processor.apply_emboss()
    processor.save_image("output_emboss.jpg")
    
    # Sharpen
    processor.load_image("input.jpg")
    processor.apply_sharpen()
    processor.save_image("output_sharpen.jpg")
    
    # Custom filter (edge enhancement kernel)
    processor.load_image("input.jpg")
    edge_kernel = [
        [-1, -1, -1],
        [-1,  9, -1],
        [-1, -1, -1]
    ]
    processor.apply_custom_filter(edge_kernel)
    processor.save_image("output_custom_filter.jpg")

def example_special_effects():
    """Example of special effects."""
    processor = ImageProcessor("input.jpg")
    
    # Vignette
    processor.apply_vignette(strength=0.6)
    processor.save_image("output_vignette.jpg")
    
    # Vintage effect
    processor.load_image("input.jpg")
    processor.apply_vintage_effect()
    processor.save_image("output_vintage.jpg")
    
    # Add watermark
    processor.load_image("input.jpg")
    processor.add_watermark("© Example 2025", position=(20, 20), size=30)
    processor.save_image("output_watermark.jpg")
    
    # Pencil sketch
    processor.load_image("input.jpg")
    processor.apply_pencil_sketch()
    processor.save_image("output_sketch.jpg")
    
    # Oil painting
    processor.load_image("input.jpg")
    processor.apply_oil_painting(radius=4, intensity=15)
    processor.save_image("output_oil_painting.jpg")

def example_batch_processing():
    """Example of batch processing multiple images."""
    processor = ImageProcessor()
    
    # Define operations as a list of lambda functions
    operations = [
        lambda: processor.resize(width=800),
        lambda: processor.adjust_brightness(1.1),
        lambda: processor.adjust_contrast(1.2),
        lambda: processor.adjust_sharpness(1.3),
        lambda: processor.add_watermark("© Example 2025", position=(20, 20))
    ]
    
    # Process all images in the input directory
    results = processor.process_batch(
        source_dir="input_images",
        output_dir="output_images",
        operations=operations,
        recursive=True
    )
    
    print(f"Batch processing summary: {results}")

if __name__ == "__main__":
    # Use this section to run examples or your own processing
    
    # Uncomment the example you want to run:
    # example_basic_operations()
    # example_color_effects()
    # example_enhancement()
    # example_filters()
    # example_special_effects()
    # example_batch_processing()
    
    # Or create your own custom processing:
    processor = ImageProcessor("image.jpg")
    
    # Apply your desired operations
    processor.resize(width=1000)
    processor.adjust_brightness(1.2)
    processor.adjust_contrast(1.1)
    processor.apply_vignette(strength=0.3)
    
    # Save the result
    processor.save_image("your_processed_image.jpg")
    
    # Show the result
    processor.show_image("Final Result")