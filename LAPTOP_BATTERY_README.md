# 🔋 Laptop Battery Diagnostics Tool

## क्या है यह Tool?

यह script आपकी laptop की battery की जानकारी collect करता है और **PowerInsight Streamlit App** के लिए compatible CSV file बनाता है।

## महत्वपूर्ण बात:
- यह script हर बार चलाने पर आपकी battery का current capacity measure करता है
- **जितनी बार चलाएंगे, उतना बेहतर prediction होगा!**
- Data automatically `battery_history.csv` में save होता रहता है
- Recommended: हफ्ते में 1-2 बार चलाएं

---

## यह सभी Operating Systems पर काम करता है:
- ✅ Windows (10/11)
- ✅ macOS
- ✅ Linux

---

## कैसे Use करें? (Step-by-Step Guide)

### Step 1: Script को Run करें

**Windows पर (Administrator mode में):**
```bash
python laptop_battery_diagnostics.py
```

**macOS/Linux पर:**
```bash
python3 laptop_battery_diagnostics.py
```

### Step 2: Output को समझें

Script 3 files बनाएगा:

1. **JSON Report** (`laptop_battery_diagnostics_YYYYMMDD_HHMMSS.json`)
   - Complete battery diagnostic information
   - Technical details

2. **History File** (`battery_history.csv`)
   - यह file हर run में update होती है
   - सभी readings को store करती है
   - इसे delete मत करें!

3. **Prediction File** (`battery_data_for_prediction_YYYYMMDD_HHMMSS.csv`)
   - Streamlit app में upload करने के लिए
   - Battery history की copy होती है

### Step 3: Streamlit App में Upload करें

1. Streamlit app खोलें (Replit में already चल रहा है)
2. Sidebar में "📁 Data" section देखें
3. "Upload CSV" button click करें
4. Latest `battery_data_for_prediction_*.csv` file select करें
5. Done! अब predictions देखें

---

## Script क्या Data Collect करता है?

### Format:
```csv
cycle,capacity
350,2.8456
```

- **cycle**: Battery charge cycles (कितनी बार पूरा charge किया)
- **capacity**: Current battery capacity (Ah में)

### Windows:
- Design Capacity (mWh से Ah में convert)
- Full Charge Capacity (actual capacity)
- Cycle Count (XML file से)
- Battery Status

### macOS:
- Design Capacity (mAh से Ah)
- Full Charge Capacity
- Cycle Count
- Maximum Capacity %

### Linux:
- Energy Full Design (µWh से Ah)
- Energy Full (current)
- Cycle Count
- Manufacturer, Model

---

## Capacity Values समझें

**Ah क्या है?**
- Ah = Ampere-hour (battery की energy capacity)
- Example: 2.5 Ah = battery 2.5 ampere current को 1 hour तक supply कर सकती है

**Conversion:**
- 1 Ah = 1000 mAh
- Windows: mWh ÷ (Voltage × 1000) = Ah
- macOS: mAh ÷ 1000 = Ah
- Linux: µWh ÷ (Voltage × 1,000,000) = Ah

---

## Battery Health Calculation

App automatically calculate करता है:
```
Health % = (Current Capacity / Design Capacity) × 100
```

**Example:**
- Design Capacity: 3.0 Ah (जब नया था)
- Current Capacity: 2.4 Ah (अब)
- Health = (2.4 / 3.0) × 100 = **80%**

**Status:**
- **80-100%** = Excellent (उत्कृष्ट) 💚
- **60-79%** = Good (अच्छा) 🟡
- **40-59%** = Fair (ठीक-ठाक) 🟠
- **Below 40%** = Poor (खराब) 🔴

---

## Best Practices / सबसे अच्छा तरीका

### 🎯 Data Collection Strategy:

**Option 1: Regular Monitoring (Recommended)**
```
Week 1: Run script → Upload to app
Week 2: Run script → Upload to app
Week 3: Run script → Upload to app
...
```
यह तरीका सबसे accurate predictions देता है!

**Option 2: Quick Test**
```
Day 1: Run script 1 time → Upload
```
Limited predictions, but works for quick check

### 💡 Pro Tips:

1. **Same Battery State में चलाएं**
   - हमेशा 100% charged या 50% charged जैसी same state में
   - Consistency = Better predictions

2. **Regular Schedule बनाएं**
   - हर Sunday morning या हर महीने की 1 तारीख
   - Calendar reminder set करें

3. **History File को Backup करें**
   - `battery_history.csv` को cloud में save करें
   - यह आपका valuable data है!

4. **Multiple Laptops?**
   - हर laptop के लिए अलग folder बनाएं
   - या filename में laptop name add करें

---

## Important Notes / ध्यान दें:

### Windows Users:
- **MUST run as Administrator**
- Right-click Command Prompt → "Run as administrator"
- Battery connected होनी चाहिए
- Windows 10/11 supported

### macOS Users:
- No special permissions needed
- Terminal से directly run करें
- Works on all modern macOS versions

### Linux Users:
- Check: `/sys/class/power_supply/BAT0` exists
- कुछ systems में `BAT1` होता है (auto-detected)
- Sudo permissions चाहिए हो सकते हैं

---

## Streamlit App Integration

### App में क्या होता है:

1. **CSV Upload** → App validate करता है
   - Required columns: `cycle`, `capacity`
   - Minimum 10 cycles चाहिए
   - Data cleaning automatic होती है

2. **Analysis** → Multiple calculations
   - Battery Health %
   - Degradation Rate
   - Wear Level
   - Discharge Rate per cycle

3. **Predictions** → Future health estimate
   - Linear Regression
   - Polynomial Regression
   - PA-LSTM Neural Network (if model loaded)
   - RUL (Remaining Useful Life) estimation

4. **Visualization** → Beautiful charts
   - Health % vs Cycle
   - Capacity trends
   - Future predictions
   - Failure threshold markers

---

## CSV Format Example

```csv
cycle,capacity
100,2.950010
120,2.920000
145,2.885001
170,2.850010
200,2.800000
```

**Required:**
- Column names: exactly `cycle` and `capacity`
- No extra columns needed
- Comma-separated values
- Decimal numbers for capacity

---

## Troubleshooting / समस्या समाधान

### Error: "No battery detected"
```
Windows: Check battery is connected, run as Admin
macOS: Battery should be present (not desktop)
Linux: Check /sys/class/power_supply/BAT0 exists
```

### Error: "Could not extract capacity"
```
Windows: Re-run as Administrator
macOS: Update to latest macOS
Linux: Try with sudo: sudo python3 laptop_battery_diagnostics.py
```

### CSV file has only 1 row
```
यह normal है पहली बार में!
Solution: Script को regular intervals में चलाते रहें
History build होगा automatically
```

### App shows "Data must contain at least 10 cycles"
```
Script को 10+ बार चलाएं (different times पर)
या wait करें और time के साथ data collect करें
```

---

## FAQ / अक्सर पूछे जाने वाले सवाल

**Q: कितनी बार script चलाना चाहिए?**
A: Ideal: हफ्ते में 1-2 बार। Minimum: महीने में 1 बार।

**Q: क्या हर दिन चला सकते हैं?**
A: हाँ! ज्यादा data = better predictions।

**Q: Cycle count क्यों नहीं बदलता?**
A: Cycle count तभी बढ़ता है जब आप battery को 0-100% charge करते हैं। Partial charges (50-100%) = 0.5 cycle।

**Q: Design capacity क्यों ज्यादा दिखता है?**
A: वो original/factory capacity है। Current capacity कम होना normal है।

**Q: क्या ये script battery को harm करेगा?**
A: बिल्कुल नहीं! यह सिर्फ data read करता है, कुछ change नहीं करता।

**Q: App में upload के बाद predictions गलत क्यों हैं?**
A: कम data points (cycles) होने पर यह हो सकता है। ज्यादा data collect करें।

---

## Technical Details (Advanced Users)

### Capacity Calculation:

**Windows:**
```python
# powercfg report gives mWh
design_ah = design_mwh / (voltage * 1000)
current_ah = full_charge_mwh / (voltage * 1000)
```

**macOS:**
```python
# system_profiler gives mAh
design_ah = design_mah / 1000
current_ah = full_charge_mah / 1000
```

**Linux:**
```python
# /sys/class/power_supply gives µWh or µAh
design_ah = design_uwh / (voltage * 1000000)  # energy-based
# OR
design_ah = design_uah / 1000000  # charge-based
```

### Cycle Count Source:
- Windows: `powercfg /batteryreport` XML file
- macOS: `system_profiler SPPowerDataType`
- Linux: `/sys/class/power_supply/BAT*/cycle_count`

---

## Support / मदद

अगर कोई problem आए तो:
1. Error message को carefully पढ़ें
2. Troubleshooting section check करें
3. Admin/sudo permissions verify करें
4. Battery connected होनी चाहिए

---

## Happy Battery Monitoring! 🔋⚡

**Remember:** Regular monitoring = Better predictions = Longer battery life! 😊
