"""
Location detection and standardization utilities.

Provides 3-tier location detection:
1. PHI-4 text reasoning (user-provided text)
2. Windows Geolocation API (device GPS/WiFi)
3. IP-based geocoding (fallback)

All location sources are standardized to a common schema.
"""
from __future__ import annotations

import asyncio
import json
import re
from dataclasses import dataclass, field, asdict
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

import httpx

from ..config import get_settings


class LocationSource(str, Enum):
    """Source of location data."""
    USER_TEXT = "user_text"
    DEVICE_GPS = "device_gps"
    IP_GEOCODE = "ip_geocode"
    MANUAL = "manual"
    UNKNOWN = "unknown"


@dataclass
class StandardLocation:
    """
    Standardized location schema.
    
    All location detection methods return data in this format.
    """
    # Primary address fields
    address_line: Optional[str] = None
    city: Optional[str] = None
    state_province: Optional[str] = None
    country: Optional[str] = None
    postal_code: Optional[str] = None
    
    # Coordinates
    latitude: Optional[float] = None
    longitude: Optional[float] = None
    altitude_meters: Optional[float] = None
    
    # Accuracy and metadata
    accuracy_meters: Optional[float] = None
    source: LocationSource = LocationSource.UNKNOWN
    confidence: float = 0.0  # 0-1 confidence in the location
    
    # Raw data for debugging
    raw_input: Optional[str] = None
    raw_response: Optional[Dict[str, Any]] = field(default_factory=dict)
    
    # Timestamp
    timestamp: Optional[str] = None
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        result = asdict(self)
        result["source"] = self.source.value
        return result
    
    def get_display_string(self) -> str:
        """Get human-readable location string."""
        parts = []
        if self.address_line:
            parts.append(self.address_line)
        if self.city:
            parts.append(self.city)
        if self.state_province:
            parts.append(self.state_province)
        if self.country:
            parts.append(self.country)
        if self.postal_code:
            parts.append(self.postal_code)
        
        if parts:
            return ", ".join(parts)
        
        if self.latitude is not None and self.longitude is not None:
            return f"({self.latitude:.6f}, {self.longitude:.6f})"
        
        return "Unknown Location"
    
    @classmethod
    def from_coordinates(
        cls,
        latitude: float,
        longitude: float,
        source: LocationSource = LocationSource.UNKNOWN,
        accuracy: Optional[float] = None,
    ) -> "StandardLocation":
        """Create from coordinates."""
        return cls(
            latitude=latitude,
            longitude=longitude,
            accuracy_meters=accuracy,
            source=source,
            confidence=0.8 if accuracy and accuracy < 100 else 0.5,
        )


class LocationDetector:
    """
    Multi-tier location detection system.
    
    Priority order:
    1. PHI-4 text reasoning (if user text provided)
    2. Windows Geolocation API (if available)
    3. IP geocoding (fallback)
    """
    
    def __init__(self):
        settings = get_settings()
        self.phi4_endpoint = settings.phi4_endpoint
        self.phi4_api_key = settings.phi4_api_key
        self.phi4_model_name = settings.phi4_model_name
        
        # IP geocoding service
        self._ip_geocode_url = "http://ip-api.com/json/"
    
    async def detect_location(
        self,
        user_text: Optional[str] = None,
        try_device_location: bool = True,
        try_ip_geocode: bool = True,
    ) -> StandardLocation:
        """
        Detect location using the 3-tier system.
        
        Args:
            user_text: Optional user-provided location text
            try_device_location: Whether to try Windows Geolocation
            try_ip_geocode: Whether to try IP geocoding as fallback
            
        Returns:
            StandardLocation with the best available location data
        """
        from datetime import datetime
        
        # Tier 1: PHI-4 text reasoning
        if user_text and user_text.strip():
            location = await self._parse_location_with_phi4(user_text)
            if location and (location.city or location.country or location.latitude):
                location.timestamp = datetime.utcnow().isoformat()
                return location
        
        # Tier 2: Windows Geolocation API
        if try_device_location:
            location = await self._get_device_location()
            if location and location.latitude is not None:
                location.timestamp = datetime.utcnow().isoformat()
                return location
        
        # Tier 3: IP geocoding
        if try_ip_geocode:
            location = await self._get_ip_location()
            if location:
                location.timestamp = datetime.utcnow().isoformat()
                return location
        
        # No location available
        return StandardLocation(
            source=LocationSource.UNKNOWN,
            confidence=0.0,
            timestamp=datetime.utcnow().isoformat(),
        )
    
    async def _parse_location_with_phi4(self, text: str) -> Optional[StandardLocation]:
        """
        Parse user text to extract location using PHI-4 reasoning.
        
        Args:
            text: User-provided location text
            
        Returns:
            StandardLocation or None if parsing fails
        """
        if not self.phi4_endpoint:
            return None
        
        prompt = f"""Extract location information from the following text and return it as JSON.

User text: "{text}"

Return a JSON object with these fields (use null for unknown values):
{{
    "address_line": "street address if mentioned",
    "city": "city name",
    "state_province": "state or province",
    "country": "country name",
    "postal_code": "zip or postal code",
    "latitude": null or number,
    "longitude": null or number,
    "confidence": 0.0 to 1.0 based on how clear the location is
}}

Only return the JSON object, no other text."""

        try:
            async with httpx.AsyncClient(timeout=30) as client:
                headers = {
                    "Content-Type": "application/json",
                    "api-key": self.phi4_api_key or "",
                }
                
                payload = {
                    "messages": [
                        {"role": "system", "content": "You are a location parsing assistant. Extract location data from text and return structured JSON."},
                        {"role": "user", "content": prompt},
                    ],
                    "max_tokens": 500,
                    "temperature": 0.1,
                    "model": self.phi4_model_name,
                }
                
                resp = await client.post(
                    self.phi4_endpoint,
                    json=payload,
                    headers=headers,
                )
                
                if resp.status_code >= 400:
                    return None
                
                data = resp.json()
                choices = data.get("choices", [])
                if not choices:
                    return None
                
                content = choices[0].get("message", {}).get("content", "")
                
                # Extract JSON from response
                json_match = re.search(r'\{[^{}]*\}', content, re.DOTALL)
                if not json_match:
                    return None
                
                parsed = json.loads(json_match.group())
                
                return StandardLocation(
                    address_line=parsed.get("address_line"),
                    city=parsed.get("city"),
                    state_province=parsed.get("state_province"),
                    country=parsed.get("country"),
                    postal_code=parsed.get("postal_code"),
                    latitude=parsed.get("latitude"),
                    longitude=parsed.get("longitude"),
                    source=LocationSource.USER_TEXT,
                    confidence=float(parsed.get("confidence", 0.7)),
                    raw_input=text,
                    raw_response=parsed,
                )
                
        except Exception as e:
            print(f"PHI-4 location parsing error: {e}")
            return None
    
    async def _get_device_location(self) -> Optional[StandardLocation]:
        """
        Get location from Windows Geolocation API.
        
        Uses winsdk.windows.devices.geolocation if available.
        
        Returns:
            StandardLocation or None if unavailable
        """
        try:
            # Try to import Windows SDK
            from winsdk.windows.devices.geolocation import Geolocator, PositionStatus
            
            geolocator = Geolocator()
            
            # Check if location is allowed
            access_status = await asyncio.to_thread(
                lambda: geolocator.location_status
            )
            
            if access_status == PositionStatus.NOT_AVAILABLE:
                print("Windows Geolocation: Not available")
                return None
            
            # Get position with timeout
            async def get_position():
                loop = asyncio.get_event_loop()
                position = await loop.run_in_executor(
                    None,
                    lambda: geolocator.get_geoposition_async().get()
                )
                return position
            
            try:
                position = await asyncio.wait_for(get_position(), timeout=10.0)
            except asyncio.TimeoutError:
                print("Windows Geolocation: Timeout")
                return None
            
            if position and position.coordinate:
                coord = position.coordinate
                
                # Get accuracy
                accuracy = None
                if hasattr(coord, 'accuracy'):
                    accuracy = coord.accuracy
                
                return StandardLocation(
                    latitude=coord.latitude,
                    longitude=coord.longitude,
                    altitude_meters=coord.altitude if hasattr(coord, 'altitude') else None,
                    accuracy_meters=accuracy,
                    source=LocationSource.DEVICE_GPS,
                    confidence=0.9 if accuracy and accuracy < 50 else 0.7,
                )
                
        except ImportError:
            print("Windows Geolocation: winsdk not available")
        except Exception as e:
            print(f"Windows Geolocation error: {e}")
        
        return None
    
    async def _get_ip_location(self) -> Optional[StandardLocation]:
        """
        Get approximate location from IP address.
        
        Uses ip-api.com free service.
        
        Returns:
            StandardLocation or None if unavailable
        """
        try:
            async with httpx.AsyncClient(timeout=10) as client:
                resp = await client.get(self._ip_geocode_url)
                
                if resp.status_code != 200:
                    return None
                
                data = resp.json()
                
                if data.get("status") != "success":
                    return None
                
                return StandardLocation(
                    city=data.get("city"),
                    state_province=data.get("regionName"),
                    country=data.get("country"),
                    postal_code=data.get("zip"),
                    latitude=data.get("lat"),
                    longitude=data.get("lon"),
                    source=LocationSource.IP_GEOCODE,
                    confidence=0.4,  # IP geolocation is approximate
                    raw_response=data,
                )
                
        except Exception as e:
            print(f"IP geocoding error: {e}")
        
        return None
    
    async def reverse_geocode(
        self,
        latitude: float,
        longitude: float,
    ) -> Optional[StandardLocation]:
        """
        Convert coordinates to address using reverse geocoding.
        
        Args:
            latitude: Latitude coordinate
            longitude: Longitude coordinate
            
        Returns:
            StandardLocation with address information
        """
        try:
            # Use Nominatim (OpenStreetMap) for reverse geocoding
            url = f"https://nominatim.openstreetmap.org/reverse?lat={latitude}&lon={longitude}&format=json"
            
            async with httpx.AsyncClient(timeout=10) as client:
                resp = await client.get(
                    url,
                    headers={"User-Agent": "InsightsV2/1.0"}
                )
                
                if resp.status_code != 200:
                    return None
                
                data = resp.json()
                address = data.get("address", {})
                
                return StandardLocation(
                    address_line=data.get("display_name", "").split(",")[0] if data.get("display_name") else None,
                    city=address.get("city") or address.get("town") or address.get("village"),
                    state_province=address.get("state"),
                    country=address.get("country"),
                    postal_code=address.get("postcode"),
                    latitude=latitude,
                    longitude=longitude,
                    source=LocationSource.MANUAL,
                    confidence=0.85,
                    raw_response=data,
                )
                
        except Exception as e:
            print(f"Reverse geocoding error: {e}")
        
        return None


# Singleton instance
_location_detector: Optional[LocationDetector] = None


def get_location_detector() -> LocationDetector:
    """Get or create the location detector singleton."""
    global _location_detector
    if _location_detector is None:
        _location_detector = LocationDetector()
    return _location_detector


__all__ = [
    "LocationSource",
    "StandardLocation", 
    "LocationDetector",
    "get_location_detector",
]
