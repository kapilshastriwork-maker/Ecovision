"""
EcoVision — Report Generator Module
Generates PDF, JSON, and CSV reports from analysis data.
"""

import os
import io
import json
import csv
import re
from datetime import datetime

import numpy as np

from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
    HRFlowable, Image as RLImage, PageBreak
)
from reportlab.lib.enums import TA_CENTER, TA_LEFT


class NumpyEncoder(json.JSONEncoder):
    """Custom JSON encoder that converts numpy types to native Python types."""
    def default(self, obj):
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)


class ReportGenerator:
    """Generates PDF, JSON, and CSV reports from EcoVision analysis data."""

    def __init__(self):
        self.styles = getSampleStyleSheet()
        self.output_dir = "reports/"
        os.makedirs(self.output_dir, exist_ok=True)

    def _sanitise_filename(self, name):
        """Remove characters unsafe for filenames."""
        return re.sub(r'[^\w\-_]', '_', name)

    def generate_pdf(self, analysis_data, language='en'):
        """
        Generate a professional PDF report from analysis data.

        Args:
            analysis_data (dict): Combined analysis results.
            language (str): 'en' or 'hi'.

        Returns:
            tuple: (file_path str, BytesIO buffer)
        """
        farm_name = self._sanitise_filename(analysis_data.get('farm_name', 'Farm'))
        date_str = datetime.now().strftime('%Y%m%d_%H%M')
        filename = f"ecovision_{farm_name}_{date_str}.pdf"
        filepath = os.path.join(self.output_dir, filename)

        buffer = io.BytesIO()

        def build_doc(target):
            doc = SimpleDocTemplate(
                target,
                pagesize=A4,
                leftMargin=2 * cm,
                rightMargin=2 * cm,
                topMargin=2 * cm,
                bottomMargin=2 * cm
            )

            story = []
            styles = self.styles

            title_style = ParagraphStyle(
                'EcoTitle',
                parent=styles['Title'],
                fontSize=22,
                textColor=colors.HexColor('#2d6a2d'),
                fontName='Helvetica-Bold',
                alignment=TA_CENTER,
                spaceAfter=6
            )
            heading_style = ParagraphStyle(
                'EcoHeading',
                parent=styles['Heading2'],
                fontSize=13,
                textColor=colors.HexColor('#1a4a1a'),
                fontName='Helvetica-Bold',
                spaceBefore=14,
                spaceAfter=6
            )
            body_style = ParagraphStyle(
                'EcoBody',
                parent=styles['Normal'],
                fontSize=10,
                fontName='Helvetica',
                spaceAfter=4
            )
            small_style = ParagraphStyle(
                'EcoSmall',
                parent=styles['Normal'],
                fontSize=8,
                fontName='Helvetica',
                textColor=colors.grey
            )

            # ── PAGE 1: HEADER & SUMMARY ──────────────────────────────────────
            if language == 'hi':
                title_text = 'ईकोविज़न फसल स्वास्थ्य रिपोर्ट'
            else:
                title_text = 'EcoVision Crop Health Report'

            story.append(Paragraph(title_text, title_style))
            story.append(Paragraph(
                f"{analysis_data.get('farm_name', '')} — {analysis_data.get('analysis_date', '')}",
                ParagraphStyle('sub', parent=styles['Normal'], alignment=TA_CENTER, fontSize=11,
                               textColor=colors.grey, fontName='Helvetica')
            ))
            story.append(Spacer(1, 0.3 * cm))
            story.append(HRFlowable(width="100%", thickness=2, color=colors.HexColor('#2d6a2d')))
            story.append(Spacer(1, 0.4 * cm))

            # Status badge
            overall_status = analysis_data.get('ndvi_stats', {}).get('overall_status', 'Unknown')
            status_colours = {
                'Healthy': colors.HexColor('#2d6a2d'),
                'Moderate Concern': colors.HexColor('#b37700'),
                'Critical': colors.HexColor('#8b0000')
            }
            badge_colour = status_colours.get(overall_status, colors.grey)
            badge_table = Table(
                [[Paragraph(f'Overall Status: {overall_status}',
                            ParagraphStyle('badge', parent=styles['Normal'],
                                           fontName='Helvetica-Bold', fontSize=12,
                                           textColor=colors.white, alignment=TA_CENTER))]],
                colWidths=[12 * cm]
            )
            badge_table.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (-1, -1), badge_colour),
                ('ROUNDEDCORNERS', [5]),
                ('TOPPADDING', (0, 0), (-1, -1), 8),
                ('BOTTOMPADDING', (0, 0), (-1, -1), 8),
                ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
            ]))
            story.append(badge_table)
            story.append(Spacer(1, 0.5 * cm))

            # Farm summary table
            ndvi_stats = analysis_data.get('ndvi_stats', {})
            summary_data = [
                ['Field', 'Value'],
                ['Farm Name', analysis_data.get('farm_name', 'N/A')],
                ['Farmer Name', analysis_data.get('farmer_name', 'N/A')],
                ['Location', f"{analysis_data.get('latitude', 'N/A')}, {analysis_data.get('longitude', 'N/A')}"],
                ['Analysis Date', analysis_data.get('analysis_date', 'N/A')],
                ['Mean NDVI', str(ndvi_stats.get('mean_ndvi', 'N/A'))],
                ['Health Status', overall_status],
            ]
            summary_table = Table(summary_data, colWidths=[6 * cm, 10 * cm])
            summary_table.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#2d6a2d')),
                ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
                ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
                ('FONTNAME', (0, 1), (-1, -1), 'Helvetica'),
                ('FONTSIZE', (0, 0), (-1, -1), 10),
                ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.HexColor('#f0f7f0'), colors.white]),
                ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#cccccc')),
                ('TOPPADDING', (0, 0), (-1, -1), 6),
                ('BOTTOMPADDING', (0, 0), (-1, -1), 6),
                ('LEFTPADDING', (0, 0), (-1, -1), 8),
            ]))
            story.append(summary_table)
            story.append(PageBreak())

            # ── PAGE 2: NDVI ANALYSIS ─────────────────────────────────────────
            story.append(Paragraph('Vegetation Health Analysis', heading_style))
            story.append(HRFlowable(width="100%", thickness=1, color=colors.HexColor('#cccccc')))
            story.append(Spacer(1, 0.3 * cm))

            # NDVI heatmap image
            ndvi_buf = analysis_data.get('ndvi_heatmap_buffer')
            if ndvi_buf:
                ndvi_buf.seek(0)
                img = RLImage(ndvi_buf, width=14 * cm, height=9 * cm)
                story.append(img)
                story.append(Spacer(1, 0.4 * cm))

            # NDVI stats table
            ndvi_table_data = [
                ['Healthy %', 'Moderate Stress %', 'Severe Stress %', 'Mean NDVI'],
                [
                    str(ndvi_stats.get('healthy_pct', 'N/A')),
                    str(ndvi_stats.get('moderate_pct', 'N/A')),
                    str(ndvi_stats.get('severe_pct', 'N/A')),
                    str(ndvi_stats.get('mean_ndvi', 'N/A'))
                ]
            ]
            ndvi_table = Table(ndvi_table_data, colWidths=[4 * cm, 4 * cm, 4 * cm, 4 * cm])
            ndvi_table.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#333333')),
                ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
                ('FONTNAME', (0, 0), (-1, -1), 'Helvetica-Bold'),
                ('FONTSIZE', (0, 0), (-1, -1), 10),
                ('BACKGROUND', (0, 1), (0, 1), colors.HexColor('#c8f0c8')),
                ('BACKGROUND', (1, 1), (1, 1), colors.HexColor('#fff3b0')),
                ('BACKGROUND', (2, 1), (2, 1), colors.HexColor('#f0c8c8')),
                ('BACKGROUND', (3, 1), (3, 1), colors.HexColor('#e8e8e8')),
                ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
                ('GRID', (0, 0), (-1, -1), 0.5, colors.grey),
                ('TOPPADDING', (0, 0), (-1, -1), 7),
                ('BOTTOMPADDING', (0, 0), (-1, -1), 7),
            ]))
            story.append(ndvi_table)
            story.append(PageBreak())

            # ── PAGE 3: WATER STRESS & WEATHER ───────────────────────────────
            story.append(Paragraph('Water Stress Analysis', heading_style))
            story.append(HRFlowable(width="100%", thickness=1, color=colors.HexColor('#cccccc')))
            story.append(Spacer(1, 0.3 * cm))

            zones = analysis_data.get('zones', [])
            if not zones:
                story.append(Paragraph('No significant water stress zones detected.', body_style))
            else:
                zone_data = [['Zone ID', 'Type', 'Severity', 'Area %']]
                for z in zones:
                    zone_data.append([
                        str(z.get('id', '')),
                        z.get('type', ''),
                        z.get('severity', ''),
                        str(z.get('area_pct', ''))
                    ])
                zone_table = Table(zone_data, colWidths=[3 * cm, 6 * cm, 3 * cm, 4 * cm])
                severity_colours = {'High': colors.HexColor('#f0c8c8'),
                                    'Medium': colors.HexColor('#fff3b0'),
                                    'Low': colors.HexColor('#fff9e0')}
                zone_style = [
                    ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#2d6a2d')),
                    ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
                    ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
                    ('FONTNAME', (0, 1), (-1, -1), 'Helvetica'),
                    ('FONTSIZE', (0, 0), (-1, -1), 10),
                    ('GRID', (0, 0), (-1, -1), 0.5, colors.grey),
                    ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
                    ('TOPPADDING', (0, 0), (-1, -1), 6),
                    ('BOTTOMPADDING', (0, 0), (-1, -1), 6),
                ]
                for i, z in enumerate(zones, start=1):
                    bg = severity_colours.get(z.get('severity', ''), colors.white)
                    zone_style.append(('BACKGROUND', (0, i), (-1, i), bg))
                zone_table.setStyle(TableStyle(zone_style))
                story.append(zone_table)

            story.append(Spacer(1, 0.6 * cm))
            story.append(Paragraph('Weather Conditions (Last 14 Days)', heading_style))
            story.append(HRFlowable(width="100%", thickness=1, color=colors.HexColor('#cccccc')))
            story.append(Spacer(1, 0.3 * cm))

            weather = analysis_data.get('weather_data', {})
            weather_table_data = [
                ['Parameter', 'Value'],
                ['Avg Max Temperature', f"{weather.get('avg_max_temp', 'N/A')} °C"],
                ['Avg Min Temperature', f"{weather.get('avg_min_temp', 'N/A')} °C"],
                ['Avg Humidity', f"{weather.get('avg_humidity', 'N/A')} %"],
                ['Total Precipitation (14d)', f"{weather.get('total_precipitation_14d', 'N/A')} mm"],
                ['Recent Precipitation (7d)', f"{weather.get('recent_precipitation_7d', 'N/A')} mm"],
            ]
            weather_table = Table(weather_table_data, colWidths=[9 * cm, 7 * cm])
            weather_table.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#1a3a6e')),
                ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
                ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
                ('FONTNAME', (0, 1), (-1, -1), 'Helvetica'),
                ('FONTSIZE', (0, 0), (-1, -1), 10),
                ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.HexColor('#eaf0fa'), colors.white]),
                ('GRID', (0, 0), (-1, -1), 0.5, colors.grey),
                ('TOPPADDING', (0, 0), (-1, -1), 6),
                ('BOTTOMPADDING', (0, 0), (-1, -1), 6),
                ('LEFTPADDING', (0, 0), (-1, -1), 8),
            ]))
            story.append(weather_table)
            story.append(PageBreak())

            # ── PAGE 4: DIAGNOSIS & RECOMMENDATIONS ──────────────────────────
            story.append(Paragraph('Diagnosis and Recommendations', heading_style))
            story.append(HRFlowable(width="100%", thickness=1, color=colors.HexColor('#cccccc')))
            story.append(Spacer(1, 0.4 * cm))

            diagnosis = analysis_data.get('diagnosis', {})
            priority = diagnosis.get('priority', 'NONE')
            priority_colours = {
                'HIGH': colors.HexColor('#8b0000'),
                'उच्च': colors.HexColor('#8b0000'),
                'MEDIUM': colors.HexColor('#b37700'),
                'मध्यम': colors.HexColor('#b37700'),
                'LOW': colors.HexColor('#2d6a2d'),
                'निम्न': colors.HexColor('#2d6a2d'),
                'NONE': colors.HexColor('#444444'),
                'कोई नहीं': colors.HexColor('#444444'),
            }
            p_colour = priority_colours.get(priority, colors.grey)

            priority_badge = Table(
                [[Paragraph(f'Priority: {priority}',
                            ParagraphStyle('pb', parent=styles['Normal'],
                                           fontName='Helvetica-Bold', fontSize=13,
                                           textColor=colors.white, alignment=TA_CENTER))]],
                colWidths=[8 * cm]
            )
            priority_badge.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (-1, -1), p_colour),
                ('TOPPADDING', (0, 0), (-1, -1), 8),
                ('BOTTOMPADDING', (0, 0), (-1, -1), 8),
                ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
            ]))
            story.append(priority_badge)
            story.append(Spacer(1, 0.4 * cm))

            story.append(Paragraph(
                f"<b>Cause:</b> {diagnosis.get('cause', 'N/A')}",
                ParagraphStyle('cause', parent=styles['Normal'], fontSize=11,
                               fontName='Helvetica-Bold', spaceAfter=10)
            ))

            action_style = ParagraphStyle(
                'action',
                parent=styles['Normal'],
                fontSize=10,
                fontName='Helvetica',
                backColor=colors.HexColor('#f5f5f5'),
                borderColor=colors.HexColor('#aaaaaa'),
                borderWidth=1,
                borderPadding=10,
                spaceAfter=12
            )
            story.append(Paragraph(diagnosis.get('action', 'N/A'), action_style))

            story.append(Spacer(1, 1 * cm))
            story.append(HRFlowable(width="100%", thickness=1, color=colors.grey))
            story.append(Spacer(1, 0.3 * cm))
            story.append(Paragraph(
                'Generated by EcoVision | Manipal University Jaipur | BCA Project 2026',
                ParagraphStyle('footer', parent=styles['Normal'], fontSize=8,
                               textColor=colors.grey, alignment=TA_CENTER)
            ))

            doc.build(story)

        # Build to disk
        build_doc(filepath)

        # Build to buffer
        build_doc(buffer)
        buffer.seek(0)

        return filepath, buffer

    def generate_json(self, analysis_data):
        """
        Serialise analysis data to a JSON string (excludes BytesIO buffers).

        Args:
            analysis_data (dict): Combined analysis results.

        Returns:
            str: Formatted JSON string.
        """
        clean = {k: v for k, v in analysis_data.items()
                 if not hasattr(v, 'read')}
        return json.dumps(clean, indent=2, cls=NumpyEncoder, default=str)

    def generate_csv(self, analysis_data):
        """
        Serialise analysis data to a CSV string.

        Args:
            analysis_data (dict): Combined analysis results.

        Returns:
            str: CSV-formatted string.
        """
        output = io.StringIO()
        writer = csv.writer(output)

        # Metadata
        writer.writerow(['Section', 'Field', 'Value'])
        writer.writerow(['Farm', 'Farm Name', analysis_data.get('farm_name', '')])
        writer.writerow(['Farm', 'Farmer Name', analysis_data.get('farmer_name', '')])
        writer.writerow(['Farm', 'Latitude', analysis_data.get('latitude', '')])
        writer.writerow(['Farm', 'Longitude', analysis_data.get('longitude', '')])
        writer.writerow(['Farm', 'Analysis Date', analysis_data.get('analysis_date', '')])

        # NDVI stats
        ndvi = analysis_data.get('ndvi_stats', {})
        for k, v in ndvi.items():
            writer.writerow(['NDVI', k, v])

        # Zones
        zones = analysis_data.get('zones', [])
        if zones:
            writer.writerow([])
            writer.writerow(['Zone ID', 'Type', 'Severity', 'Area %', 'Centroid X', 'Centroid Y'])
            for z in zones:
                writer.writerow([
                    z.get('id', ''), z.get('type', ''), z.get('severity', ''),
                    z.get('area_pct', ''), z.get('centroid_x', ''), z.get('centroid_y', '')
                ])

        # Weather
        weather = analysis_data.get('weather_data', {})
        writer.writerow([])
        writer.writerow(['Weather', 'Avg Max Temp (°C)', weather.get('avg_max_temp', '')])
        writer.writerow(['Weather', 'Avg Min Temp (°C)', weather.get('avg_min_temp', '')])
        writer.writerow(['Weather', 'Avg Humidity (%)', weather.get('avg_humidity', '')])
        writer.writerow(['Weather', 'Total Precip 14d (mm)', weather.get('total_precipitation_14d', '')])
        writer.writerow(['Weather', 'Recent Precip 7d (mm)', weather.get('recent_precipitation_7d', '')])

        return output.getvalue()
