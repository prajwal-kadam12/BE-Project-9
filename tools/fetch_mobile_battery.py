"""
PowerInsight USB Battery Reader — companion script.

Run this on YOUR OWN laptop (the one your phone is plugged into).
It reads the phone's battery info over USB and prints a JSON result.
You then paste / upload that JSON into the PowerInsight Streamlit app.

This file is fully self-contained — you only need:
    * Python 3.8+
    * For Android: ADB installed (`adb` on PATH)
        - Windows : Android Platform Tools
        - macOS   : brew install android-platform-tools
        - Linux   : sudo apt install android-tools-adb
    * For iPhone: pymobiledevice3
        - pip install pymobiledevice3
        - Windows: also install iTunes (for Apple's USB drivers)
        - Linux  : also install usbmuxd + libimobiledevice-utils

Usage:
    python fetch_mobile_battery.py                # auto-detect
    python fetch_mobile_battery.py --android      # force Android (ADB)
    python fetch_mobile_battery.py --iphone       # force iPhone
    python fetch_mobile_battery.py -o battery.json
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from typing import Any


# ---------------------------------------------------------------------------
# Android (ADB) helpers
# ---------------------------------------------------------------------------

def _adb(args: list[str], timeout: int = 10) -> tuple[int, str, str]:
    """Run `adb <args>` and return (returncode, stdout, stderr)."""
    if shutil.which("adb") is None:
        raise FileNotFoundError(
            "ADB is not installed or not on PATH. Install Android Platform Tools."
        )
    proc = subprocess.run(
        ["adb"] + args,
        capture_output=True, text=True, timeout=timeout,
    )
    return proc.returncode, proc.stdout.strip(), proc.stderr.strip()


def _adb_shell(cmd: str) -> str | None:
    """Run an `adb shell` command, return stripped stdout or None on failure."""
    try:
        rc, out, _ = _adb(["shell", cmd])
        if rc == 0 and out:
            return out
    except Exception:
        pass
    return None


def _parse_dumpsys_battery(text: str) -> dict[str, Any]:
    """Parse the `dumpsys battery` output into a friendly dict."""
    info: dict[str, Any] = {}
    for line in text.splitlines():
        line = line.strip()
        if ":" not in line:
            continue
        k, _, v = line.partition(":")
        k = k.strip().lower().replace(" ", "_")
        v = v.strip()
        if v.lstrip("-").isdigit():
            try:
                info[k] = int(v)
                continue
            except Exception:
                pass
        if v.lower() in ("true", "false"):
            info[k] = (v.lower() == "true")
            continue
        info[k] = v
    return info


def fetch_android() -> dict[str, Any]:
    """Read battery + device info from a USB-connected Android phone via ADB."""
    # 1. Check ADB exists
    if shutil.which("adb") is None:
        return {
            "error": "ADB is not installed (or not on PATH).",
            "hint": (
                "Install Android Platform Tools from "
                "https://developer.android.com/tools/releases/platform-tools "
                "and make sure `adb` works from your terminal."
            ),
        }

    # 2. Check device is visible
    try:
        rc, out, err = _adb(["devices"])
    except Exception as e:
        return {"error": f"Could not run adb: {e}"}

    device_lines = [
        l for l in out.splitlines()
        if l.strip() and "List of devices" not in l and "*" not in l
    ]
    connected = [l for l in device_lines if l.endswith("\tdevice")]
    if not connected:
        return {
            "error": "No Android device detected over USB.",
            "hint": (
                "1) Plug in the phone with the original cable. "
                "2) Settings → About phone → tap Build number 7 times to unlock "
                "Developer Options. "
                "3) Settings → Developer options → enable USB debugging. "
                "4) On the phone, tap Allow when the 'Allow USB debugging?' "
                "prompt appears. "
                "5) Re-run this script."
            ),
            "adb_devices_output": out or err,
        }

    # 3. Device info
    device = {
        "manufacturer": _adb_shell("getprop ro.product.manufacturer") or "Unknown",
        "brand":        _adb_shell("getprop ro.product.brand") or "Unknown",
        "model":        _adb_shell("getprop ro.product.model") or "Unknown",
        "device":       _adb_shell("getprop ro.product.device") or "",
        "android_ver":  _adb_shell("getprop ro.build.version.release") or "",
        "sdk":          _adb_shell("getprop ro.build.version.sdk") or "",
        "serial":       connected[0].split("\t")[0],
    }

    # 4. Battery info via dumpsys
    battery: dict[str, Any] = {}
    raw_dumpsys = _adb_shell("dumpsys battery")
    if raw_dumpsys:
        battery = _parse_dumpsys_battery(raw_dumpsys)

    # 5. Health/cycle from /sys (works on most devices, requires no root)
    extra: dict[str, Any] = {}
    sys_paths = {
        "design_capacity_uah": "/sys/class/power_supply/battery/charge_full_design",
        "full_capacity_uah":   "/sys/class/power_supply/battery/charge_full",
        "cycle_count":         "/sys/class/power_supply/battery/cycle_count",
        "voltage_now_uv":      "/sys/class/power_supply/battery/voltage_now",
        "current_now_ua":      "/sys/class/power_supply/battery/current_now",
        "temp_decideg_c":      "/sys/class/power_supply/battery/temp",
        "technology":          "/sys/class/power_supply/battery/technology",
        "battery_type":        "/sys/class/power_supply/battery/type",
    }
    for key, path in sys_paths.items():
        val = _adb_shell(f"cat {path} 2>/dev/null")
        if val is not None and val != "":
            extra[key] = val

    # 6. Compute health %
    health_pct: float | None = None
    try:
        d = float(extra.get("design_capacity_uah", "") or 0)
        f = float(extra.get("full_capacity_uah", "") or 0)
        if d > 0 and f > 0:
            health_pct = round((f / d) * 100.0, 1)
    except Exception:
        pass

    cycles: int | None = None
    try:
        if extra.get("cycle_count"):
            cycles = int(extra["cycle_count"])
    except Exception:
        pass

    return {
        "platform": "android",
        "device": device,
        "battery": battery,
        "raw_extra": extra,
        "computed": {
            "battery_health_pct": health_pct,
            "cycle_count": cycles,
        },
    }


# ---------------------------------------------------------------------------
# iPhone (pymobiledevice3) helpers
# ---------------------------------------------------------------------------

def fetch_iphone() -> dict[str, Any]:
    """Read battery + device info from a USB-connected iPhone."""
    # 1. Check pymobiledevice3 is importable
    try:
        from pymobiledevice3.lockdown import create_using_usbmux  # type: ignore
        from pymobiledevice3.exceptions import NoDeviceConnectedError  # type: ignore
    except ImportError:
        return {
            "error": "pymobiledevice3 is not installed.",
            "hint": (
                "Run: pip install pymobiledevice3\n"
                "On Windows you'll also need iTunes installed for Apple's USB drivers.\n"
                "On Linux: sudo apt install usbmuxd libimobiledevice-utils"
            ),
        }

    # 2. Try to connect (handle both sync and async pymobiledevice3 versions)
    import asyncio
    import inspect

    try:
        client = create_using_usbmux()
        if inspect.iscoroutine(client):
            client = asyncio.run(client)
    except NoDeviceConnectedError:
        return {
            "error": "No iPhone detected over USB.",
            "hint": (
                "1) Plug in the iPhone with the original cable. "
                "2) Unlock the iPhone. "
                "3) Tap 'Trust this Computer' on the prompt and enter your passcode. "
                "4) Re-run this script."
            ),
        }
    except Exception as e:
        return {
            "error": f"Could not reach the iPhone: {e}",
            "hint": (
                "Make sure the device is unlocked and trusted. On Windows you also "
                "need iTunes installed for Apple's USB drivers. On Linux make sure "
                "usbmuxd is running."
            ),
        }

    if client is None:
        return {
            "error": "No iPhone detected over USB.",
            "hint": (
                "Plug in the iPhone, unlock it, and tap 'Trust this Computer'."
            ),
        }

    # 3. Pull device info (defensive — different pymobiledevice3 versions expose
    # different attributes)
    short: dict[str, Any] = {}
    all_values: dict[str, Any] = {}
    try:
        si = getattr(client, "short_info", None)
        if isinstance(si, dict):
            short = si
    except Exception:
        pass
    try:
        av = getattr(client, "all_values", None)
        if isinstance(av, dict):
            all_values = av
    except Exception:
        pass

    device = {
        "device_name":   short.get("DeviceName") or all_values.get("DeviceName"),
        "model":         short.get("ProductType") or all_values.get("ProductType"),
        "ios_version":   short.get("ProductVersion") or all_values.get("ProductVersion"),
        "build":         all_values.get("BuildVersion"),
        "serial":        short.get("SerialNumber") or all_values.get("SerialNumber"),
        "udid":          short.get("UniqueDeviceID") or all_values.get("UniqueDeviceID"),
        "hardware":      all_values.get("HardwareModel"),
    }

    # 4. Battery info via the diagnostics domain
    battery: dict[str, Any] = {}
    try:
        get_value = getattr(client, "get_value", None)
        if get_value is not None:
            bat = get_value("com.apple.mobile.battery") or {}
            if isinstance(bat, dict):
                for k, v in bat.items():
                    battery[str(k).lower()] = v
    except Exception:
        pass

    # Some devices expose IORegistry battery values too
    try:
        get_value = getattr(client, "get_value", None)
        if get_value is not None:
            io_bat = get_value("com.apple.mobile.battery", "BatteryCurrentCapacity")
            if io_bat is not None and "current_capacity" not in battery:
                battery["current_capacity"] = io_bat
    except Exception:
        pass

    # 5. Compute health %
    health_pct: float | None = None
    try:
        cur = battery.get("appleraw_currentcapacity") or battery.get("current_capacity")
        design = battery.get("designcapacity") or battery.get("design_capacity")
        if cur and design and float(design) > 0:
            health_pct = round((float(cur) / float(design)) * 100.0, 1)
    except Exception:
        pass

    cycles = battery.get("cyclecount") or battery.get("cycle_count")
    try:
        cycles = int(cycles) if cycles is not None else None
    except Exception:
        cycles = None

    return {
        "platform": "iphone",
        "device": device,
        "battery": battery,
        "computed": {
            "battery_health_pct": health_pct,
            "cycle_count": cycles,
        },
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser(
        description="Read mobile battery info over USB.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    g = parser.add_mutually_exclusive_group()
    g.add_argument("--android", action="store_true", help="Force Android (ADB) path.")
    g.add_argument("--iphone",  action="store_true", help="Force iPhone path.")
    parser.add_argument(
        "-o", "--output", type=str, default=None,
        help="Optional path to save the JSON result (e.g. battery.json).",
    )
    args = parser.parse_args()

    if args.android:
        result = fetch_android()
    elif args.iphone:
        result = fetch_iphone()
    else:
        # Auto-detect: try Android first, then iPhone if Android failed
        result = fetch_android()
        if isinstance(result, dict) and result.get("error"):
            iphone_result = fetch_iphone()
            # If iPhone succeeded, use that; otherwise keep Android (more useful hints)
            if isinstance(iphone_result, dict) and not iphone_result.get("error"):
                result = iphone_result

    text = json.dumps(result, indent=2, default=str)
    print(text)

    if args.output:
        try:
            with open(args.output, "w", encoding="utf-8") as f:
                f.write(text)
            print(f"\nSaved to: {args.output}", file=sys.stderr)
        except Exception as e:
            print(f"\nWarning: could not write {args.output}: {e}", file=sys.stderr)

    return 1 if (isinstance(result, dict) and result.get("error")) else 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\nCancelled.", file=sys.stderr)
        sys.exit(130)
