"""
ForgeAI Tool: Weather API (Open-Meteo — keyless, public)
Fetches current weather and optional forecast for a city or lat/lon.
"""
from __future__ import annotations

from typing import Optional

import requests

# Geocoding API (Open-Meteo partner, keyless)
GEOCODING_URL = "https://geocoding-api.open-meteo.com/v1/search"
WEATHER_URL = "https://api.open-meteo.com/v1/forecast"

WMO_CODES = {
    0: "Clear sky",
    1: "Mainly clear",
    2: "Partly cloudy",
    3: "Overcast",
    45: "Foggy",
    48: "Depositing rime fog",
    51: "Light drizzle",
    53: "Moderate drizzle",
    55: "Dense drizzle",
    61: "Slight rain",
    63: "Moderate rain",
    65: "Heavy rain",
    71: "Slight snowfall",
    73: "Moderate snowfall",
    75: "Heavy snowfall",
    80: "Slight showers",
    81: "Moderate showers",
    82: "Violent showers",
    95: "Thunderstorm",
    96: "Thunderstorm with slight hail",
    99: "Thunderstorm with heavy hail",
}


def get_weather(city: str = "", latitude: float = None, longitude: float = None) -> dict:
    """
    Get current weather for a city name or lat/lon coordinates.

    Args:
        city: City name (e.g., "Singapore", "Hamburg")
        latitude: Decimal latitude (alternative to city)
        longitude: Decimal longitude (alternative to city)

    Returns:
        dict with temperature, weather description, wind speed, humidity
    """
    lat, lon, location_name = latitude, longitude, city

    # Geocode city name if lat/lon not provided
    if (lat is None or lon is None) and city:
        try:
            geo_resp = requests.get(
                GEOCODING_URL,
                params={"name": city, "count": 1, "language": "en", "format": "json"},
                timeout=10,
            )
            geo_data = geo_resp.json()
            results = geo_data.get("results", [])
            if not results:
                return {"error": f"City not found: {city!r}"}
            loc = results[0]
            lat = loc["latitude"]
            lon = loc["longitude"]
            location_name = f"{loc['name']}, {loc.get('country', '')}"
        except Exception as e:
            return {"error": f"Geocoding failed: {e}"}

    if lat is None or lon is None:
        return {"error": "Must provide either city name or latitude+longitude"}

    try:
        params = {
            "latitude": lat,
            "longitude": lon,
            "current": [
                "temperature_2m",
                "relative_humidity_2m",
                "apparent_temperature",
                "weather_code",
                "wind_speed_10m",
                "wind_direction_10m",
            ],
            "temperature_unit": "celsius",
            "wind_speed_unit": "kmh",
            "timezone": "auto",
        }
        resp = requests.get(WEATHER_URL, params=params, timeout=10)
        data = resp.json()

        current = data.get("current", {})
        wmo = current.get("weather_code", -1)

        return {
            "location": location_name,
            "latitude": lat,
            "longitude": lon,
            "temperature_celsius": current.get("temperature_2m"),
            "feels_like_celsius": current.get("apparent_temperature"),
            "humidity_percent": current.get("relative_humidity_2m"),
            "wind_speed_kmh": current.get("wind_speed_10m"),
            "wind_direction_degrees": current.get("wind_direction_10m"),
            "weather_description": WMO_CODES.get(wmo, f"Code {wmo}"),
            "weather_code": wmo,
            "time": current.get("time"),
        }
    except Exception as e:
        return {"error": f"Weather fetch failed: {e}"}


TOOL_SCHEMA = {
    "name": "weather_api",
    "description": (
        "Fetches current weather conditions (temperature, humidity, wind, description) "
        "for a city name or geographic coordinates. Uses the keyless Open-Meteo API. "
        "Use only when weather or climate data is explicitly relevant to the brief."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "city": {
                "type": "string",
                "description": "City name, e.g. 'Singapore' or 'Hamburg'",
            },
            "latitude": {
                "type": "number",
                "description": "Decimal latitude (optional if city is provided)",
            },
            "longitude": {
                "type": "number",
                "description": "Decimal longitude (optional if city is provided)",
            },
        },
        "required": [],
    },
    "handler": get_weather,
}
