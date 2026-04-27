import subprocess
import json
import logging
from datetime import datetime

# Configure logging
logger = logging.getLogger(__name__)

class AndroidDiagnostics:
    def __init__(self):
        pass

    def check_connection(self):
        """Check if an Android device is connected via ADB"""
        try:
            device_id = self.get_device_id()
            return device_id is not None
        except Exception:
            return False

    def run_adb(self, command):
        """Run adb command and return output"""
        try:
            # Determine path to ADB
            import os
            current_dir = os.path.dirname(os.path.abspath(__file__))
            local_adb = os.path.join(current_dir, "platform-tools", "platform-tools", "adb.exe")
            
            adb_cmd = local_adb if os.path.exists(local_adb) else "adb"
            
            # Use specific encoding and error handling
            # Ensure command list uses the correct executable
            full_cmd = [adb_cmd] + command
            
            result = subprocess.check_output(full_cmd, stderr=subprocess.STDOUT)
            return result.decode("utf-8", errors='ignore').strip()
        except subprocess.CalledProcessError as e:
            logger.error(f"ADB Error: {e.output.decode('utf-8', errors='ignore')}")
            raise Exception(f"ADB Error: {e.output.decode('utf-8', errors='ignore')}")
        except FileNotFoundError:
            raise Exception("ADB not found. Please ensure Android Debug Bridge (ADB) is installed and in your PATH.")

    def get_device_id(self):
        """Get connected device ID"""
        try:
            devices = self.run_adb(["devices"]).splitlines()
            for line in devices[1:]:
                if line.strip() and "device" in line and "unauthorized" not in line:
                    return line.split()[0]
            return None
        except Exception:
            return None

    def get_connection_details(self):
        """Get raw details about connection status for debugging"""
        try:
            output = self.run_adb(["devices"])
            return output
        except Exception as e:
            return f"Error running ADB: {str(e)}"

    def get_device_info(self):
        """Basic device info"""
        try:
            if not self.get_device_id():
                raise Exception("No device connected")

            info = {
                "model": self.run_adb(["shell", "getprop", "ro.product.model"]),
                "brand": self.run_adb(["shell", "getprop", "ro.product.brand"]),
                "manufacturer": self.run_adb(["shell", "getprop", "ro.product.manufacturer"]),
                "android_version": self.run_adb(["shell", "getprop", "ro.build.version.release"]),
                "sdk_version": self.run_adb(["shell", "getprop", "ro.build.version.sdk"]),
            }
            return info
        except Exception as e:
            logger.error(f"Error getting device info: {e}")
            return {"error": str(e)}

    def get_battery_info(self):
        """Battery diagnostics"""
        try:
            if not self.get_device_id():
                raise Exception("No device connected")

            output = self.run_adb(["shell", "dumpsys", "battery"])
            battery = {}
            for line in output.splitlines():
                if ":" in line:
                    key, value = line.split(":", 1)
                    battery[key.strip()] = value.strip()
            
            # Normalize some keys for easier UI consumption
            normalized = {
                'level': battery.get('level', '0'),
                'voltage': battery.get('voltage', '0'),
                'temperature': battery.get('temperature', '0'),
                'technology': battery.get('technology', 'Unknown'),
                'status': self._parse_status(battery.get('status', '1')),
                'health': self._parse_health(battery.get('health', '1')),
                'ac_powered': battery.get('AC powered', 'false') == 'true',
                'usb_powered': battery.get('USB powered', 'false') == 'true',
                'raw': battery
            }
            return normalized
        except Exception as e:
            logger.error(f"Error getting battery info: {e}")
            return {"error": str(e)}

    def _parse_status(self, status_code):
        statuses = {
            '1': 'Unknown', '2': 'Charging', '3': 'Discharging', 
            '4': 'Not Charging', '5': 'Full'
        }
        return statuses.get(str(status_code), str(status_code))

    def _parse_health(self, health_code):
        healths = {
            '1': 'Unknown', '2': 'Good', '3': 'Overheat', '4': 'Dead',
            '5': 'Over Voltage', '6': 'Unspecified Failure', '7': 'Cold'
        }
        return healths.get(str(health_code), str(health_code))


class IPhoneDiagnostics:
    def __init__(self):
        self.connected = False
        self.lockdown = None

    def connect(self):
        """Initialize connection to iPhone"""
        try:
            import pymobiledevice3
            from pymobiledevice3.lockdown import LockdownClient
            self.lockdown = LockdownClient()
            self.connected = True
            return True, f"Connected to: {self.lockdown.display_name}"
        except ImportError:
            return False, "pymobiledevice3 library not installed"
        except Exception as e:
            self.connected = False
            return False, str(e)

    def get_device_info(self):
        """Get comprehensive device information"""
        if not self.connected or not self.lockdown:
            return {"error": "Device not connected"}
            
        try:
            info = {}
            # Basic device info
            info['device_name'] = self.lockdown.display_name
            info['device_model'] = self.lockdown.get_value(key='ProductType')
            info['ios_version'] = self.lockdown.get_value(key='ProductVersion')
            info['serial_number'] = self.lockdown.get_value(key='SerialNumber')
            info['device_class'] = self.lockdown.get_value(key='DeviceClass')
            info['device_color'] = self.lockdown.get_value(key='DeviceColor')
            
            return info
        except Exception as e:
            return {"error": str(e)}

    def get_battery_info(self):
        """Get detailed battery information"""
        if not self.connected or not self.lockdown:
            return {"error": "Device not connected"}
            
        try:
            battery_info = {}
            
            # Get battery information
            current_capacity = self.lockdown.get_value(
                domain='com.apple.mobile.battery', key='BatteryCurrentCapacity'
            )
            is_charging = self.lockdown.get_value(
                domain='com.apple.mobile.battery', key='BatteryIsCharging'
            )
            fully_charged = self.lockdown.get_value(
                domain='com.apple.mobile.battery', key='FullyCharged'
            )
            design_capacity = self.lockdown.get_value(
                domain='com.apple.mobile.battery', key='DesignCapacity'
            ) # This might not be available on all devices, use with caution
            
            # Iterate to find other hidden keys if needed, but sticking to basics for now
            
            battery_info['current_capacity'] = current_capacity
            battery_info['is_charging'] = is_charging
            battery_info['fully_charged'] = fully_charged
            
            # Simple Health Calculation if Design Capacity is available, else just raw data
            # Note: DesignCapacity isn't always exposed via lockdown. 
            # Often 'CycleCount' might be available.
            cycle_count = self.lockdown.get_value(
                 domain='com.apple.mobile.battery', key='CycleCount'
            )
            battery_info['cycle_count'] = cycle_count
            
            return battery_info
            
        except Exception as e:
            return {"error": str(e)}
