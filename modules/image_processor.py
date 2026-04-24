"""
EcoVision — Image Processor Module
Handles validation, loading, and preprocessing of field images.
"""

import numpy as np
import cv2
from PIL import Image
import io


class ImageProcessor:
    """Handles image validation, loading, and preprocessing for NDVI analysis."""

    VALID_FORMATS = {'PNG', 'JPG', 'JPEG', 'TIF', 'TIFF'}
    MIN_SIZE = 50

    def validate_and_load(self, uploaded_file):
        """
        Validate and load an uploaded image file.

        Args:
            uploaded_file: A file-like object from Streamlit's file_uploader.

        Returns:
            numpy.ndarray: Float32 array normalised to [0.0, 1.0], shape (H, W, 3).

        Raises:
            ValueError: If format is invalid, file is corrupted, or image is too small.
        """
        # Determine extension
        if hasattr(uploaded_file, 'name'):
            ext = uploaded_file.name.split('.')[-1].upper()
        else:
            ext = 'JPG'

        if ext not in self.VALID_FORMATS:
            raise ValueError(
                f"Invalid format '{ext}'. Supported formats: {', '.join(sorted(self.VALID_FORMATS))}"
            )

        try:
            if hasattr(uploaded_file, 'read'):
                data = uploaded_file.read()
                image = Image.open(io.BytesIO(data)).convert('RGB')
            elif isinstance(uploaded_file, np.ndarray):
                # Accept raw numpy arrays (used by demo image generator)
                arr = uploaded_file.astype(np.float32)
                if arr.max() > 1.0:
                    arr = arr / 255.0
                if arr.ndim == 2:
                    arr = np.stack([arr, arr, arr], axis=-1)
                return arr
            else:
                image = Image.open(uploaded_file).convert('RGB')
        except Exception as e:
            raise ValueError(f"Could not open image file. It may be corrupted. Details: {e}")

        width, height = image.size
        if width < self.MIN_SIZE or height < self.MIN_SIZE:
            raise ValueError(
                f"Image is too small ({width}x{height}). Minimum size is {self.MIN_SIZE}x{self.MIN_SIZE} pixels."
            )

        image_array = np.array(image, dtype=np.float32) / 255.0
        return image_array

    def preprocess(self, image_array):
        """
        Preprocess a normalised image array for NDVI calculation.

        Extracts the Red channel and uses the Green channel as a NIR proxy.
        Applies Gaussian blur to reduce sensor noise.

        Args:
            image_array (numpy.ndarray): Float32 RGB array normalised to [0, 1].

        Returns:
            dict: {'red': 2D array, 'nir': 2D array, 'original': original array}
        """
        red_band = image_array[:, :, 0].copy()
        nir_band = image_array[:, :, 1].copy()  # Green as NIR proxy

        # Apply Gaussian blur (3x3 kernel, sigma=1) to reduce noise
        red_band = cv2.GaussianBlur(red_band, (3, 3), 1)
        nir_band = cv2.GaussianBlur(nir_band, (3, 3), 1)

        return {
            'red': red_band,
            'nir': nir_band,
            'original': image_array
        }

    def get_image_info(self, image_array):
        """
        Return basic metadata about the image array.

        Args:
            image_array (numpy.ndarray): The image array.

        Returns:
            dict: width, height, channels, size_str.
        """
        height, width = image_array.shape[:2]
        channels = image_array.shape[2] if image_array.ndim == 3 else 1
        return {
            'width': width,
            'height': height,
            'channels': channels,
            'size_str': f"{width} x {height}"
        }
