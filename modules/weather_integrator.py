"""
EcoVision — Weather Integrator Module
Fetches 14-day weather data from NASA POWER API and generates crop stress diagnosis.
"""

import requests
from datetime import datetime, timedelta


class WeatherIntegrator:
    """Fetches weather data from NASA POWER API and correlates with NDVI findings."""

    def __init__(self):
        self.cache = {}
        self.cache_duration_hours = 24
        self.base_url = "https://power.larc.nasa.gov/api/temporal/daily/point"

    def fetch_weather(self, latitude, longitude):
        """
        Fetch 14-day weather data for a location, with caching.

        Args:
            latitude (float): Decimal latitude.
            longitude (float): Decimal longitude.

        Returns:
            dict: Weather summary with averages and totals, plus data_available flag.
        """
        cache_key = f"{latitude:.2f}_{longitude:.2f}"

        # Check cache
        if cache_key in self.cache:
            timestamp, cached_data = self.cache[cache_key]
            age_hours = (datetime.now() - timestamp).total_seconds() / 3600
            if age_hours < self.cache_duration_hours:
                return cached_data

        try:
            end_date = datetime.now()
            start_date = end_date - timedelta(days=14)

            params = {
                'parameters': 'T2M_MAX,T2M_MIN,PRECTOTCORR,RH2M',
                'community': 'AG',
                'longitude': longitude,
                'latitude': latitude,
                'start': start_date.strftime('%Y%m%d'),
                'end': end_date.strftime('%Y%m%d'),
                'format': 'JSON'
            }

            response = requests.get(self.base_url, params=params, timeout=15)
            response.raise_for_status()
            data = response.json()

            params_data = data['properties']['parameter']

            t2m_max = list(params_data['T2M_MAX'].values())
            t2m_min = list(params_data['T2M_MIN'].values())
            precip = list(params_data['PRECTOTCORR'].values())
            humidity = list(params_data['RH2M'].values())

            # Filter out fill values (-999)
            t2m_max = [v for v in t2m_max if v != -999]
            t2m_min = [v for v in t2m_min if v != -999]
            precip = [v for v in precip if v != -999]
            humidity = [v for v in humidity if v != -999]

            avg_max_temp = round(sum(t2m_max) / len(t2m_max), 1) if t2m_max else 30.0
            avg_min_temp = round(sum(t2m_min) / len(t2m_min), 1) if t2m_min else 20.0
            avg_humidity = round(sum(humidity) / len(humidity), 1) if humidity else 60.0
            total_precipitation = round(sum(precip), 1) if precip else 20.0
            recent_precipitation = round(sum(precip[-7:]), 1) if len(precip) >= 7 else round(sum(precip), 1)

            result = {
                'avg_max_temp': avg_max_temp,
                'avg_min_temp': avg_min_temp,
                'avg_humidity': avg_humidity,
                'total_precipitation_14d': total_precipitation,
                'recent_precipitation_7d': recent_precipitation,
                'data_available': True,
                'latitude': latitude,
                'longitude': longitude
            }

            self.cache[cache_key] = (datetime.now(), result)
            return result

        except Exception as e:
            return {
                'avg_max_temp': 30.0,
                'avg_min_temp': 20.0,
                'avg_humidity': 60.0,
                'total_precipitation_14d': 20.0,
                'recent_precipitation_7d': 10.0,
                'data_available': False,
                'error': str(e)
            }

    def get_stress_diagnosis(self, ndvi_stats, weather_data, language='en'):
        """
        Correlate NDVI statistics with weather data to produce an actionable diagnosis.

        Args:
            ndvi_stats (dict): Output from NDVICalculator.get_statistics().
            weather_data (dict): Output from fetch_weather().
            language (str): 'en' or 'hi'.

        Returns:
            dict: Diagnosis with cause, action recommendation, and priority.
        """
        DIAGNOSES = {
            'heat_drought': {
                'en': {
                    'cause': 'Heat and Drought Stress',
                    'action': 'URGENT: Irrigate within 24-48 hours. Apply at least 50mm water equivalent. Consider shade netting for sensitive crops.',
                    'priority': 'HIGH'
                },
                'hi': {
                    'cause': 'गर्मी और सूखे का तनाव',
                    'action': 'तत्काल: 24-48 घंटों में सिंचाई करें। कम से कम 50mm पानी दें। संवेदनशील फसलों के लिए शेड नेटिंग का उपयोग करें।',
                    'priority': 'उच्च'
                }
            },
            'waterlogging': {
                'en': {
                    'cause': 'Waterlogging / Excess Moisture',
                    'action': 'HIGH PRIORITY: Improve field drainage immediately. Do NOT irrigate for the next 5-7 days. Create drainage channels if absent.',
                    'priority': 'HIGH'
                },
                'hi': {
                    'cause': 'जलभराव / अधिक नमी',
                    'action': 'उच्च प्राथमिकता: तुरंत जल निकासी सुधारें। अगले 5-7 दिनों तक सिंचाई न करें। जल निकासी नालियां बनाएं।',
                    'priority': 'उच्च'
                }
            },
            'drought_moderate_rain': {
                'en': {
                    'cause': 'Crop Stress — Possible Disease or Nutrient Deficiency',
                    'action': 'Conduct soil testing. Check for pest or disease signs. Review fertiliser schedule. Consider foliar micronutrient spray.',
                    'priority': 'MEDIUM'
                },
                'hi': {
                    'cause': 'फसल तनाव — संभावित रोग या पोषक तत्व की कमी',
                    'action': 'मिट्टी परीक्षण करें। कीट या बीमारी के संकेत जांचें। उर्वरक कार्यक्रम की समीक्षा करें।',
                    'priority': 'मध्यम'
                }
            },
            'heat_stress': {
                'en': {
                    'cause': 'Heat Stress',
                    'action': 'Apply foliar spraying during cooler parts of the day. Consider night irrigation if possible. Mulching can help retain soil moisture.',
                    'priority': 'MEDIUM'
                },
                'hi': {
                    'cause': 'गर्मी का तनाव',
                    'action': 'दिन के ठंडे समय में पत्तियों पर छिड़काव करें। यदि संभव हो तो रात में सिंचाई करें। मिट्टी की नमी बनाए रखने के लिए मल्चिंग करें।',
                    'priority': 'मध्यम'
                }
            },
            'general_stress': {
                'en': {
                    'cause': 'General Crop Stress — Monitor Closely',
                    'action': 'Monitor field closely over next 7 days. Check irrigation schedule. Review recent pesticide and fertiliser applications.',
                    'priority': 'LOW'
                },
                'hi': {
                    'cause': 'सामान्य फसल तनाव — नज़दीकी निगरानी करें',
                    'action': 'अगले 7 दिनों तक खेत की निगरानी करें। सिंचाई कार्यक्रम जांचें।',
                    'priority': 'निम्न'
                }
            },
            'healthy': {
                'en': {
                    'cause': 'Crop Appears Healthy',
                    'action': 'No immediate action required. Continue current farming practices. Schedule next monitoring in 7-10 days.',
                    'priority': 'NONE'
                },
                'hi': {
                    'cause': 'फसल स्वस्थ प्रतीत होती है',
                    'action': 'कोई तत्काल कार्रवाई की आवश्यकता नहीं। वर्तमान कृषि प्रक्रियाएं जारी रखें। 7-10 दिनों में अगली निगरानी करें।',
                    'priority': 'कोई नहीं'
                }
            }
        }

        status = ndvi_stats.get('overall_status', 'Healthy')
        max_temp = weather_data.get('avg_max_temp', 30.0)
        recent_precip = weather_data.get('recent_precipitation_7d', 10.0)

        if status == 'Critical' and max_temp > 38 and recent_precip < 10:
            key = 'heat_drought'
        elif status == 'Critical' and recent_precip > 50:
            key = 'waterlogging'
        elif status == 'Critical' and 10 <= recent_precip <= 50:
            key = 'drought_moderate_rain'
        elif status == 'Moderate Concern' and max_temp > 40:
            key = 'heat_stress'
        elif status == 'Moderate Concern':
            key = 'general_stress'
        else:
            key = 'healthy'

        lang = language if language in ('en', 'hi') else 'en'
        return DIAGNOSES[key][lang]
