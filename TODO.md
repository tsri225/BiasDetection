# Fix Time Display Issue in app.py

## Status: In Progress

### Step 1: Create TODO.md [✅ Complete]

### Step 2: Fix /report/<report_id> route in app.py [✅ Complete]
- Replaced custom IST logic with `serialize_report(report)`
- Uses consistent `format_dt_ist()` for IST display

### Step 3: Test time display [Pending]
- Check /reports page timestamps  
- Check individual /report/{id} page
- Verify IST offset (UTC+5:30)

### Step 4: Verify zoneinfo/tzdata [Pending]
- Ensure zoneinfo available or suggest `pip install tzdata`

### Step 5: Complete task [Pending]
