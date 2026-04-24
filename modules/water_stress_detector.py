"""
EcoVision — Water Stress Detector Module
Detects drought and waterlogging zones using OpenCV morphological analysis.
"""

import numpy as np
import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches


class WaterStressDetector:
    """Detects and classifies water stress zones from NDVI arrays."""

    def detect(self, ndvi_array, weather_data=None):
        """
        Detect water stress zones in the NDVI array.

        Args:
            ndvi_array (numpy.ndarray): 2D float32 NDVI array.
            weather_data (dict, optional): Weather data from WeatherIntegrator.

        Returns:
            tuple: (zones list, total_stressed_pct float)
                   zones is a list of dicts with zone details.
        """
        # Create binary stress mask: stressed pixels = 255, healthy = 0
        stress_mask = np.where(ndvi_array < 0.3, 255, 0).astype(np.uint8)

        # Morphological opening to remove small noise patches
        kernel = np.ones((5, 5), np.uint8)
        stress_mask = cv2.morphologyEx(stress_mask, cv2.MORPH_OPEN, kernel)

        total_pixels = ndvi_array.size
        image_shape = ndvi_array.shape

        # Find connected components
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
            stress_mask, connectivity=8
        )

        zones = []
        total_stressed_pct = 0.0

        for label in range(1, num_labels):  # skip background (label 0)
            area = stats[label, cv2.CC_STAT_AREA]
            area_pct = area / total_pixels * 100

            if area_pct < 1.0:
                continue  # skip tiny noise components

            centroid_x = float(centroids[label][0])
            centroid_y = float(centroids[label][1])
            x = int(stats[label, cv2.CC_STAT_LEFT])
            y = int(stats[label, cv2.CC_STAT_TOP])
            w = int(stats[label, cv2.CC_STAT_WIDTH])
            h = int(stats[label, cv2.CC_STAT_HEIGHT])

            zone_type = self.classify_zone_type(stats[label], (centroid_x, centroid_y), image_shape, weather_data)

            if area_pct < 10:
                severity = "Low"
            elif area_pct < 30:
                severity = "Medium"
            else:
                severity = "High"

            zones.append({
                'id': len(zones) + 1,
                'type': zone_type,
                'severity': severity,
                'area_pct': round(area_pct, 1),
                'centroid_x': round(centroid_x, 1),
                'centroid_y': round(centroid_y, 1),
                'bounding_box': (x, y, w, h)
            })

            total_stressed_pct += area_pct

        total_stressed_pct = min(round(total_stressed_pct, 1), 100.0)
        return zones, total_stressed_pct

    def classify_zone_type(self, component_stats, centroid, image_shape, weather_data):
        """
        Classify a stress zone as Drought Zone or Waterlogging Zone.

        Args:
            component_stats: OpenCV stats row for this component.
            centroid (tuple): (x, y) centroid coordinates.
            image_shape (tuple): (height, width) of the image.
            weather_data (dict, optional): Weather information.

        Returns:
            str: "Drought Zone" or "Waterlogging Zone"
        """
        if weather_data:
            recent_precip = weather_data.get('recent_precipitation_7d', 0)
            max_temp = weather_data.get('avg_max_temp', 0)

            if recent_precip > 50:
                return "Waterlogging Zone"
            if max_temp > 38 and recent_precip < 10:
                return "Drought Zone"

        height, width = image_shape
        cx, cy = centroid

        # Check if centroid is in outer 20% edges
        edge_x = width * 0.20
        edge_y = height * 0.20

        if cx < edge_x or cx > (width - edge_x) or cy < edge_y or cy > (height - edge_y):
            return "Waterlogging Zone"

        return "Drought Zone"

    def generate_visualization(self, original_image, ndvi_array, zones):
        """
        Generate a three-panel stress zone visualisation figure.

        Panel 1: Original image
        Panel 2: NDVI heatmap with zone bounding boxes
        Panel 3: Stress zone overlay map on white background

        Args:
            original_image (numpy.ndarray): Float32 RGB image array.
            ndvi_array (numpy.ndarray): 2D float32 NDVI array.
            zones (list): List of zone dicts from detect().

        Returns:
            matplotlib.figure.Figure
        """
        fig, axes = plt.subplots(1, 3, figsize=(18, 6))

        # Panel 1 — Original image
        axes[0].imshow(np.clip(original_image, 0, 1))
        axes[0].set_title('Original Image', fontsize=13, fontweight='bold')
        axes[0].axis('off')

        # Panel 2 — NDVI heatmap with zone boxes
        axes[1].imshow(ndvi_array, cmap='RdYlGn', vmin=-1, vmax=1)
        axes[1].set_title('NDVI Map with Stress Zones', fontsize=13, fontweight='bold')
        axes[1].axis('off')

        for zone in zones:
            x, y, w, h = zone['bounding_box']
            colour = 'orange' if zone['type'] == 'Drought Zone' else 'blue'
            rect = mpatches.Rectangle((x, y), w, h, linewidth=2,
                                       edgecolor=colour, facecolor='none')
            axes[1].add_patch(rect)
            axes[1].text(x + 3, y + 12, f"Z{zone['id']} {zone['severity']}",
                         color=colour, fontsize=7, fontweight='bold',
                         bbox=dict(facecolor='white', alpha=0.5, pad=1))

        # Panel 3 — Stress zone map on white background
        axes[2].set_xlim(0, ndvi_array.shape[1])
        axes[2].set_ylim(ndvi_array.shape[0], 0)
        axes[2].set_facecolor('white')
        axes[2].set_title('Stress Zone Map', fontsize=13, fontweight='bold')
        axes[2].axis('off')

        legend_patches = []
        for zone in zones:
            x, y, w, h = zone['bounding_box']
            colour = 'red' if zone['type'] == 'Drought Zone' else 'blue'
            rect = mpatches.FancyBboxPatch((x, y), w, h,
                                            facecolor=colour, alpha=0.4,
                                            edgecolor=colour, linewidth=1.5)
            axes[2].add_patch(rect)

        if zones:
            drought_patch = mpatches.Patch(color='red', alpha=0.4, label='Drought Zone')
            water_patch = mpatches.Patch(color='blue', alpha=0.4, label='Waterlogging Zone')
            axes[2].legend(handles=[drought_patch, water_patch],
                           loc='lower right', fontsize=9)

        fig.tight_layout()
        return fig

    def get_summary(self, zones, total_stressed_pct):
        """
        Produce a summary dictionary for detected stress zones.

        Args:
            zones (list): List of zone dicts from detect().
            total_stressed_pct (float): Total stressed area percentage.

        Returns:
            dict: Summary with counts, severity, and action flag.
        """
        if not zones:
            return {
                'total_zones': 0,
                'drought_zones': 0,
                'waterlogging_zones': 0,
                'total_stressed_pct': 0.0,
                'highest_severity': 'None',
                'requires_immediate_action': False
            }

        drought_zones = sum(1 for z in zones if z['type'] == 'Drought Zone')
        waterlogging_zones = sum(1 for z in zones if z['type'] == 'Waterlogging Zone')

        severity_order = {'High': 3, 'Medium': 2, 'Low': 1}
        highest = max(zones, key=lambda z: severity_order.get(z['severity'], 0))
        highest_severity = highest['severity']

        return {
            'total_zones': len(zones),
            'drought_zones': drought_zones,
            'waterlogging_zones': waterlogging_zones,
            'total_stressed_pct': round(total_stressed_pct, 1),
            'highest_severity': highest_severity,
            'requires_immediate_action': highest_severity == 'High'
        }
