"""
EcoVision — NDVI Calculator Module
Computes NDVI, classifies health zones, and generates heatmap visualisations.
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import io


class NDVICalculator:
    """Calculates and classifies NDVI from red and NIR band arrays."""

    def calculate(self, red_band, nir_band):
        """
        Calculate NDVI using vectorised numpy operations.

        NDVI = (NIR - Red) / (NIR + Red + epsilon)

        Args:
            red_band (numpy.ndarray): 2D float32 red channel array.
            nir_band (numpy.ndarray): 2D float32 NIR channel array.

        Returns:
            numpy.ndarray: 2D float32 NDVI array clipped to [-1.0, 1.0].
        """
        red = red_band.astype(np.float32)
        nir = nir_band.astype(np.float32)
        ndvi = (nir - red) / (nir + red + 1e-10)
        ndvi = np.clip(ndvi, -1.0, 1.0)
        return ndvi.astype(np.float32)

    def classify(self, ndvi_array):
        """
        Classify NDVI values into health categories.

        Categories:
            2 = Healthy         (NDVI > 0.6)
            1 = Moderate Stress (0.3 <= NDVI <= 0.6)
            0 = Severe Stress   (NDVI < 0.3)

        Args:
            ndvi_array (numpy.ndarray): 2D float32 NDVI array.

        Returns:
            numpy.ndarray: 2D integer health map array.
        """
        health_map = np.zeros(ndvi_array.shape, dtype=np.int32)
        health_map[ndvi_array >= 0.3] = 1
        health_map[ndvi_array > 0.6] = 2
        return health_map

    def get_statistics(self, ndvi_array, health_map):
        """
        Compute summary statistics from NDVI and health map arrays.

        Args:
            ndvi_array (numpy.ndarray): 2D float32 NDVI array.
            health_map (numpy.ndarray): 2D integer health classification array.

        Returns:
            dict: Percentage breakdowns, NDVI stats, and overall status string.
        """
        total_pixels = ndvi_array.size
        healthy_count = np.sum(health_map == 2)
        moderate_count = np.sum(health_map == 1)
        severe_count = np.sum(health_map == 0)

        healthy_pct = round(float(healthy_count / total_pixels * 100), 1)
        moderate_pct = round(float(moderate_count / total_pixels * 100), 1)
        severe_pct = round(float(severe_count / total_pixels * 100), 1)

        mean_ndvi = round(float(np.mean(ndvi_array)), 3)
        min_ndvi = round(float(np.min(ndvi_array)), 3)
        max_ndvi = round(float(np.max(ndvi_array)), 3)

        if healthy_pct > 60:
            overall_status = "Healthy"
        elif healthy_pct > 30:
            overall_status = "Moderate Concern"
        else:
            overall_status = "Critical"

        return {
            'healthy_pct': healthy_pct,
            'moderate_pct': moderate_pct,
            'severe_pct': severe_pct,
            'mean_ndvi': mean_ndvi,
            'min_ndvi': min_ndvi,
            'max_ndvi': max_ndvi,
            'overall_status': overall_status
        }

    def generate_heatmap(self, ndvi_array, figsize=(8, 6)):
        """
        Generate a colour heatmap of the NDVI array.

        Args:
            ndvi_array (numpy.ndarray): 2D float32 NDVI array.
            figsize (tuple): Matplotlib figure size in inches.

        Returns:
            tuple: (matplotlib.figure.Figure, io.BytesIO buffer containing PNG data)
        """
        fig, ax = plt.subplots(figsize=figsize)
        im = ax.imshow(ndvi_array, cmap='RdYlGn', vmin=-1, vmax=1)
        cbar = fig.colorbar(im, ax=ax)
        cbar.set_label('NDVI Value', fontsize=11)
        ax.set_title('NDVI Vegetation Health Map', fontsize=13, fontweight='bold')
        ax.set_xticks([])
        ax.set_yticks([])
        fig.tight_layout()

        buf = io.BytesIO()
        fig.savefig(buf, format='png', bbox_inches='tight', dpi=120)
        buf.seek(0)

        return fig, buf
