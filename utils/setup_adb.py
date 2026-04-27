import os
import zipfile
import urllib.request
import ssl
import shutil
import sys

# Parameters
ADB_URL = "https://dl.google.com/android/repository/platform-tools-latest-windows.zip"
DEST_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "platform-tools")
ZIP_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "platform-tools.zip")

def install_adb():
    print(f"Checking for ADB at: {DEST_DIR}")
    
    # Check if already installed
    adb_exe = os.path.join(DEST_DIR, "platform-tools", "adb.exe")
    if os.path.exists(adb_exe):
        print(f"✅ ADB already exists at: {adb_exe}")
        return adb_exe

    # Create destination directory
    if not os.path.exists(DEST_DIR):
        os.makedirs(DEST_DIR)

    print(f"⬇️ Downloading ADB from {ADB_URL}...")
    try:
        # Create unverified context to avoid SSL errors on some machines
        context = ssl._create_unverified_context()
        with urllib.request.urlopen(ADB_URL, context=context) as response, open(ZIP_PATH, 'wb') as out_file:
            shutil.copyfileobj(response, out_file)
        print("✅ Download complete.")

        print("📦 Extracting...")
        with zipfile.ZipFile(ZIP_PATH, 'r') as zip_ref:
            zip_ref.extractall(DEST_DIR)
        print("✅ Extraction complete.")
        
        # Cleanup zip
        os.remove(ZIP_PATH)
        
        # Verify
        if os.path.exists(adb_exe):
            print(f"🎉 ADB successfully installed at: {adb_exe}")
            return adb_exe
        else:
            print("❌ Failed to verify ADB installation.")
            return None

    except Exception as e:
        print(f"❌ Error during installation: {e}")
        return None

if __name__ == "__main__":
    install_adb()
