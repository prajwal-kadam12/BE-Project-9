import platform
import subprocess
import json
import csv
from datetime import datetime
import os
import xml.etree.ElementTree as ET

class LaptopBatteryDiagnostics:
    def __init__(self):
        self.os_type = platform.system()
        self.history_file = "battery_history.csv"
        
    def get_windows_battery_info(self):
        """Get battery info on Windows using powercfg"""
        try:
            xml_path = "battery_report.xml"
            subprocess.check_output(
                ["powercfg", "/batteryreport", "/xml", "/output", xml_path],
                stderr=subprocess.STDOUT
            )
            
            info = {
                "os": "Windows",
                "timestamp": datetime.now().isoformat(),
            }
            
            if os.path.exists(xml_path):
                try:
                    tree = ET.parse(xml_path)
                    root = tree.getroot()
                    
                    namespace = {'r': 'http://schemas.microsoft.com/windows/2015/batteryreport'}
                    if root.tag.startswith('{'):
                        ns_uri = root.tag[1:root.tag.index('}')]
                        namespace = {'r': ns_uri}
                    
                    for battery in root.findall('.//r:Battery', namespace):
                        design_capacity = battery.find('r:DesignCapacity', namespace)
                        full_charge = battery.find('r:FullChargeCapacity', namespace)
                        cycle_count = battery.find('r:CycleCount', namespace)
                        voltage_elem = battery.find('r:Voltage', namespace)
                        design_voltage = battery.find('r:DesignVoltage', namespace)
                        
                        if design_capacity is not None and design_capacity.text:
                            info['DesignCapacity'] = str(design_capacity.text)
                        if full_charge is not None and full_charge.text:
                            info['FullChargeCapacity'] = str(full_charge.text)
                        if cycle_count is not None and cycle_count.text:
                            info['cycle_count'] = str(cycle_count.text)
                        
                        if voltage_elem is not None and voltage_elem.text:
                            info['Voltage'] = str(voltage_elem.text)
                        elif design_voltage is not None and design_voltage.text:
                            info['Voltage'] = str(design_voltage.text)
                        elif design_capacity is not None and design_capacity.get('Voltage'):
                            info['Voltage'] = str(design_capacity.get('Voltage'))
                    
                except Exception as e:
                    info['xml_parse_error'] = str(e)
            
            return info
            
        except Exception as e:
            return {"error": str(e), "os": "Windows"}
    
    def get_macos_battery_info(self):
        """Get battery info on macOS using system_profiler"""
        try:
            output = subprocess.check_output(
                ["system_profiler", "SPPowerDataType"],
                stderr=subprocess.STDOUT
            ).decode("utf-8")
            
            info = {
                "os": "macOS",
                "timestamp": datetime.now().isoformat(),
            }
            
            for line in output.split('\n'):
                line = line.strip()
                if "Cycle Count:" in line:
                    info["cycle_count"] = line.split(":")[-1].strip()
                elif "Full Charge Capacity (mAh):" in line:
                    info["full_charge_capacity_mah"] = line.split(":")[-1].strip()
                elif "Design Capacity (mAh):" in line:
                    info["design_capacity_mah"] = line.split(":")[-1].strip()
                elif "Maximum Capacity:" in line:
                    info["max_capacity_percent"] = line.split(":")[-1].strip()
            
            return info
            
        except Exception as e:
            return {"error": str(e), "os": "macOS"}
    
    def get_linux_battery_info(self):
        """Get battery info on Linux from /sys/class/power_supply/"""
        try:
            battery_path = "/sys/class/power_supply/BAT0/"
            if not os.path.exists(battery_path):
                battery_path = "/sys/class/power_supply/BAT1/"
            
            info = {
                "os": "Linux",
                "timestamp": datetime.now().isoformat(),
            }
            
            files_to_read = [
                "capacity", "charge_full", "charge_full_design",
                "charge_now", "cycle_count", "energy_full", "energy_full_design",
                "energy_now", "manufacturer", "model_name", "status",
                "technology", "voltage_now"
            ]
            
            for file_name in files_to_read:
                file_path = os.path.join(battery_path, file_name)
                if os.path.exists(file_path):
                    try:
                        with open(file_path, 'r') as f:
                            info[file_name] = f.read().strip()
                    except:
                        pass
            
            return info
            
        except Exception as e:
            return {"error": str(e), "os": "Linux"}
    
    def get_battery_info(self):
        """Get battery info based on OS"""
        if self.os_type == "Windows":
            return self.get_windows_battery_info()
        elif self.os_type == "Darwin":
            return self.get_macos_battery_info()
        elif self.os_type == "Linux":
            return self.get_linux_battery_info()
        else:
            return {"error": f"Unsupported OS: {self.os_type}"}
    
    def extract_capacities(self, info):
        """Extract design capacity and current capacity in Ah"""
        design_ah = None
        current_ah = None
        
        try:
            if self.os_type == "Windows":
                if "DesignCapacity" in info and "FullChargeCapacity" in info:
                    design_mwh = float(info["DesignCapacity"])
                    current_mwh = float(info["FullChargeCapacity"])
                    
                    if "Voltage" in info:
                        voltage = float(info["Voltage"]) / 1000
                        voltage_source = "parsed_from_xml"
                    else:
                        voltage = 11.1
                        voltage_source = "assumed_default"
                    
                    design_wh = design_mwh / 1000
                    current_wh = current_mwh / 1000
                    design_ah = design_wh / voltage
                    current_ah = current_wh / voltage
                    
                    info['voltage_used'] = voltage
                    info['voltage_source'] = voltage_source
                    info['design_wh'] = design_wh
                    info['current_wh'] = current_wh
                    
            elif self.os_type == "Darwin":
                if "design_capacity_mah" in info and "full_charge_capacity_mah" in info:
                    design_mah = float(info["design_capacity_mah"])
                    current_mah = float(info["full_charge_capacity_mah"])
                    design_ah = design_mah / 1000
                    current_ah = current_mah / 1000
                    
            elif self.os_type == "Linux":
                if "energy_full_design" in info and "energy_full" in info:
                    design_uwh = float(info["energy_full_design"])
                    current_uwh = float(info["energy_full"])
                    voltage_uv = float(info.get("voltage_now", 11100000))
                    voltage = voltage_uv / 1000000
                    design_ah = (design_uwh / 1000000) / voltage
                    current_ah = (current_uwh / 1000000) / voltage
                elif "charge_full_design" in info and "charge_full" in info:
                    design_uah = float(info["charge_full_design"])
                    current_uah = float(info["charge_full"])
                    design_ah = design_uah / 1000000
                    current_ah = current_uah / 1000000
                    
        except Exception as e:
            print(f"Error extracting capacities: {e}")
            pass
        
        return design_ah, current_ah
    
    def get_last_cycle_from_history(self):
        """Get the last cycle number from history file"""
        if not os.path.exists(self.history_file):
            return 0
        
        try:
            with open(self.history_file, 'r') as f:
                lines = f.readlines()
                if len(lines) > 1:
                    last_line = lines[-1].strip()
                    if last_line:
                        cycle = int(last_line.split(',')[0])
                        return cycle
        except:
            pass
        
        return 0
    
    def get_cycle_count(self, info):
        """Extract or generate cycle count"""
        try:
            if "cycle_count" in info and info["cycle_count"]:
                cycle = int(str(info["cycle_count"]).strip())
                if cycle > 0:
                    return cycle
        except:
            pass
        
        last_cycle = self.get_last_cycle_from_history()
        if last_cycle > 0:
            return last_cycle + 1
        else:
            return 1
    
    def save_json_report(self, info, design_ah, current_ah, cycle_count):
        """Save diagnostics to JSON"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"laptop_battery_diagnostics_{timestamp}.json"
        
        report = info.copy()
        if design_ah:
            report["design_capacity_ah"] = design_ah
        if current_ah:
            report["current_capacity_ah"] = current_ah
        if design_ah and current_ah:
            report["health_percent"] = (current_ah / design_ah) * 100
        report["cycle_count_used"] = cycle_count
        
        with open(filename, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        
        print(f"\n✓ JSON Report saved as {filename}")
        return filename
    
    def append_to_history(self, cycle, capacity):
        """Append current reading to history CSV file"""
        file_exists = os.path.exists(self.history_file)
        
        with open(self.history_file, "a", newline='', encoding="utf-8") as f:
            writer = csv.writer(f)
            if not file_exists:
                writer.writerow(["cycle", "capacity"])
            writer.writerow([cycle, round(capacity, 6)])
        
        print(f"✓ Data appended to {self.history_file}")
        
    def validate_csv(self, filename):
        """Validate that CSV meets app requirements"""
        try:
            with open(filename, 'r') as f:
                reader = csv.DictReader(f)
                rows = list(reader)
                
                if len(rows) < 10:
                    return False, f"Need at least 10 data points. Currently have {len(rows)}. Run this script {10 - len(rows)} more times!"
                
                cycles = set()
                capacities = []
                for row in rows:
                    cycle = int(row['cycle'])
                    capacity = float(row['capacity'])
                    if capacity <= 0:
                        return False, "Found zero or negative capacity values"
                    if capacity < 0.5 or capacity > 20:
                        return False, f"Capacity {capacity} Ah is outside plausible range (0.5-20 Ah). Check battery data extraction!"
                    cycles.add(cycle)
                    capacities.append(capacity)
                
                if len(cycles) < 10:
                    return False, f"Need at least 10 distinct cycles. Currently have {len(cycles)}."
                
                return True, "CSV validation passed"
        except Exception as e:
            return False, f"Error validating CSV: {e}"
        
    def create_prediction_csv(self, cycle, capacity):
        """Create a new CSV file with current reading for prediction"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"battery_data_for_prediction_{timestamp}.csv"
        
        if os.path.exists(self.history_file):
            import shutil
            shutil.copy(self.history_file, filename)
            
            valid, message = self.validate_csv(filename)
            
            print(f"✓ CSV file for prediction saved as {filename}")
            print(f"  Contains historical data from {self.history_file}")
            
            if valid:
                print(f"  ✅ {message}")
                print(f"  Ready to upload to Streamlit app!")
            else:
                print(f"  ⚠️  {message}")
                print(f"  Keep running this script to collect more data!")
        else:
            with open(filename, "w", newline='', encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(["cycle", "capacity"])
                writer.writerow([cycle, round(capacity, 6)])
            print(f"✓ CSV file for prediction saved as {filename}")
            print(f"  ⚠️  First data point recorded!")
            print(f"  Run this script 9 more times to meet minimum requirements")
        
        return filename


def main():
    print("=" * 70)
    print("LAPTOP BATTERY DIAGNOSTICS TOOL")
    print("=" * 70)
    
    try:
        diag = LaptopBatteryDiagnostics()
        print(f"\nDetected OS: {diag.os_type}")
        print("\nCollecting battery information...\n")
        
        battery_info = diag.get_battery_info()
        
        if "error" in battery_info:
            print(f"❌ Error collecting battery info: {battery_info['error']}")
            return
        
        print("BATTERY INFORMATION:")
        print("-" * 70)
        for key, value in battery_info.items():
            if key not in ["raw_output", "battery_status", "xml_parse_error"]:
                print(f"{key}: {value}")
        
        design_ah, current_ah = diag.extract_capacities(battery_info)
        
        if not current_ah:
            print("\n❌ Error: Could not extract battery capacity data")
            print("Make sure to run this script with appropriate permissions")
            return
        
        cycle_count = diag.get_cycle_count(battery_info)
        
        print(f"\n{'='*70}")
        print(f"📊 EXTRACTED DATA FOR PREDICTION APP:")
        print(f"{'='*70}")
        
        if diag.os_type == "Windows" and 'voltage_used' in battery_info:
            voltage_src = battery_info.get('voltage_source', 'unknown')
            if voltage_src == "parsed_from_xml":
                print(f"✓ Voltage parsed from battery report: {battery_info['voltage_used']}V")
            else:
                print(f"⚠️  Warning: Voltage not found in report, using default: {battery_info['voltage_used']}V")
            print(f"   Design Capacity: {battery_info.get('design_wh', 0):.2f} Wh → {design_ah:.4f} Ah")
            print(f"   Current Capacity: {battery_info.get('current_wh', 0):.2f} Wh → {current_ah:.4f} Ah")
        else:
            print(f"Design Capacity: {design_ah:.4f} Ah" if design_ah else "Design Capacity: Unknown")
            print(f"Current Capacity: {current_ah:.4f} Ah")
        
        print(f"Cycle Count: {cycle_count}")
        
        if "cycle_count" not in battery_info or not battery_info.get("cycle_count"):
            print(f"  (Auto-generated - OS does not report cycle count)")
        
        if design_ah and current_ah:
            health = (current_ah / design_ah) * 100
            print(f"Battery Health: {health:.1f}%")
            
            if health >= 80:
                status = "Excellent 💚"
            elif health >= 60:
                status = "Good 🟡"
            elif health >= 40:
                status = "Fair 🟠"
            else:
                status = "Poor 🔴"
            
            print(f"Battery Status: {status}")
        print(f"{'='*70}")
        
        diag.save_json_report(battery_info, design_ah, current_ah, cycle_count)
        
        diag.append_to_history(cycle_count, current_ah)
        
        csv_file = diag.create_prediction_csv(cycle_count, current_ah)
        
        print("\n" + "=" * 70)
        print("✓ Data collection complete!")
        print("=" * 70)
        
        print("\n📋 Next Steps:")
        print("1. Upload the generated CSV file to the Streamlit app")
        print(f"   File: {csv_file}")
        print("2. Go to 'Battery Data' page in the app")
        print("3. Upload the CSV file")
        print("4. View your battery health analysis and predictions!")
        
        print("\n💡 Pro Tip:")
        print("• Run this script regularly (weekly/monthly) to build history")
        print(f"• Data is accumulated in: {diag.history_file}")
        print("• More data = better predictions!")
        
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
        print("\nTroubleshooting:")
        if platform.system() == "Windows":
            print("- Run this script as Administrator")
            print("- Ensure battery is connected")
        elif platform.system() == "Darwin":
            print("- Ensure you have necessary permissions")
        elif platform.system() == "Linux":
            print("- Check if /sys/class/power_supply/BAT0 or BAT1 exists")
            print("- You may need sudo permissions")


if __name__ == "__main__":
    main()
