# TouchDesigner Setup — ASL Caption Overlay
==========================================

## What this does
TouchDesigner receives OSC messages from inference.py and renders
an animated caption overlay. You can style this any way you like —
this guide sets up the minimal working receiver plus a clean caption look.

---

## 1. OSC In CHOP
1. In a new project, add a **CHOP → OSC In**
2. Set:
   - Network Port: `9000`
   - Active: ON
3. This CHOP will have channels matching OSC addresses:
   - `/asl/letter`   (string — use as a DAT)
   - `/asl/conf`     (float 0–1)
   - `/asl/word`     (string)
   - `/asl/active`   (0 or 1)

> **Tip**: For string values (letter, word) add an **OSC In DAT** instead,
> set the same port 9000, and filter by address `/asl/letter` etc.

---

## 2. Display the letter
1. Add a **TOP → Text TOP**
2. In the Text TOP's `text` parameter, reference the OSC In DAT:
   ```
   op('oscin1')['args', 1]
   ```
3. Style:
   - Font: your choice (e.g. "Helvetica Neue", size 200+)
   - Color: white
   - Align: centre

---

## 3. Confidence colour feedback
1. Add a **CHOP → Math CHOP** fed from the OSC In CHOP channel `/asl/conf`
2. Add a **CHOP → Null CHOP** at the end and name it `conf_null`
3. In a **Text TOP** or **Rectangle TOP**, drive the R/G/B values:
   ```python
   # In a Script CHOP or via parameter expressions:
   # Green when conf > 0.8, yellow 0.5-0.8, red below
   conf = op('conf_null')['asl/conf'][0]
   ```
   Or use a **Level TOP** with the conf value driving the Brightness.

---

## 4. Word buffer display
1. Add a second **OSC In DAT**, filter address: `/asl/word`
2. Feed into another **Text TOP** with smaller font size (~60)
3. Position it below the letter

---

## 5. Animated reveal (optional but looks great)
1. After your letter Text TOP, add a **Crop TOP** 
2. Drive the crop right edge with:
   ```
   sin(absTime.frame * 0.3) * 0.5 + 0.5
   ```
   for a scan-line effect, or
3. Add a **Blur TOP** driven by `1 - conf` so uncertain predictions
   appear blurry and sharpen as confidence rises.

---

## 6. Composite over camera
1. Add a **Video Device In TOP** (your webcam)
2. Add a **Composite TOP** or **Over TOP**:
   - Background: Video Device In TOP
   - Foreground: your caption Text TOP(s)
3. Send to **Video Device Out TOP** or window output

---

## 7. Full network summary
```
OSC In CHOP (port 9000)
  └─ Math CHOP (/asl/conf) ──→ drives opacity/colour
  └─ Select CHOP (/asl/active) ──→ drives visibility

OSC In DAT (port 9000)
  └─ /asl/letter ──→ Text TOP (big letter)
  └─ /asl/word   ──→ Text TOP (word buffer)

Video Device In TOP (webcam)
  └─ Over TOP ←── caption Text TOPs
       └─ Window COMP (fullscreen output)
```

---

## 8. Running the full system
```bash
# Terminal 1 — start inference (model must be trained first)
python inference.py --host 127.0.0.1 --port 9000

# TouchDesigner — open your .toe file
# Make sure OSC In is on port 9000 and Active is ON
```

That's it. Every prediction from Python will appear in TouchDesigner within ~30ms.