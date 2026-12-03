# Dataset Documentation

## 1. Source & Attribution
- **Name:** Student Performance Dataset (Mathematics subset: `student-mat.csv`)
- **Source:** UCI Machine Learning Repository — [Student Performance (ID 320)](https://archive.ics.uci.edu/dataset/320/student+performance)
- **Authors:** Paulo Cortez and Alice Silva (2008), University of Minho, Portugal
- **Raw File Location:** `data/raw/student-mat.csv` (semicolon `;` delimited, 395 student records, 33 attributes)
- **Raw Data Policy:** Raw files under `data/raw/` are immutable and never modified in place. All transformations write outputs to `data/processed/`.

---

## 2. Schema Modes (`absences` vs `attendance_percentage`)

### Mode A: `uci_absences` (Default)
The original UCI dataset contains an integer **`absences`** column (range `0–93`), representing the number of school absences. It does **not** record total scheduled classes or attendance percentages. Therefore, `absences` is used strictly as an absence count and is never mislabeled as an attendance percentage.

### Mode B: `attendance_enabled` (Optional Custom Dataset Support)
When integrating an institutional dataset that records class attendance counts, the system supports an optional `attendance_enabled` schema requiring:
- `total_classes` (integer > 0)
- `attended_classes` (integer between `0` and `total_classes`)

Attendance percentage is computed strictly via:

```text
attendance_percentage = (attended_classes / total_classes) * 100
```

---

## 3. Target Variable & Leakage Prevention
- **Regression Target:** `G3` — final period Mathematics grade on a `0–20` scale.
- **Classification Target:** `performance_category` — derived from `G3` using configurable inclusive thresholds in `params.yaml`:
  - `At Risk`: `0–9`
  - `Average`: `10–13`
  - `Good`: `14–16`
  - `Excellent`: `17–20`
- **Leakage Rule:** Neither `G3` nor any feature derived from `G3` is ever used as an input feature.

---

## 4. Key Features Summary
| Feature | Type | Range / Values | Description |
| :--- | :--- | :--- | :--- |
| `G1` | Numeric | `0–20` | First period grade |
| `G2` | Numeric | `0–20` | Second period grade |
| `G3` | Numeric | `0–20` | Final grade (Target) |
| `studytime` | Ordinal | `1–4` | Weekly study time (`1`: <2h, `2`: 2–5h, `3`: 5–10h, `4`: >10h) |
| `absences` | Numeric | `0–93` | Number of school absences |
| `failures` | Numeric | `0–4` | Number of past class failures (`n` if `1<=n<3`, else `4`) |
| `schoolsup` | Binary | `yes`, `no` | Extra educational support |
| `famsup` | Binary | `yes`, `no` | Family educational support |
| `activities` | Binary | `yes`, `no` | Extra-curricular activities |
| `higher` | Binary | `yes`, `no` | Wants to take higher education |
| `school`, `sex`, `address`, `famsize`, `Pstatus`, `Medu`, `Fedu`, `Mjob`, `Fjob`, `reason`, `guardian`, `traveltime`, `paid`, `nursery`, `internet`, `romantic`, `famrel`, `freetime`, `goout`, `Dalc`, `Walc`, `health` | Demographic / Behavioral | See `configs/model_config.yaml` | Full 30-feature UCI academic & social context |
