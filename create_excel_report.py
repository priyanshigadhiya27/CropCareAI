
import csv
import os
from collections import Counter, defaultdict
from datetime import datetime

from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.worksheet.table import Table, TableStyleInfo
from openpyxl.utils import get_column_letter


# ==========================================
# 1. PATHS
# ==========================================

PROJECT_DIR = r"C:\CropCareAI"
DATASET_DIR = os.path.join(PROJECT_DIR, "data", "combined_v1")

MANIFEST_PATH = os.path.join(DATASET_DIR, "dataset_manifest.csv")

REPORT_DIR = os.path.join(PROJECT_DIR, "reports")
OUTPUT_PATH = os.path.join(REPORT_DIR, "CropCareAI_Dataset_Report.xlsx")

os.makedirs(REPORT_DIR, exist_ok=True)


# ==========================================
# 2. READ DATASET MANIFEST
# ==========================================

print("Reading dataset manifest...")

if not os.path.exists(MANIFEST_PATH):
    raise FileNotFoundError(f"Manifest not found: {MANIFEST_PATH}")

with open(MANIFEST_PATH, "r", encoding="utf-8-sig", newline="") as file:
    reader = csv.DictReader(file)

    required_columns = [
        "Split",
        "Class",
        "Source",
        "Original_Path",
        "SHA256"
    ]

    if not reader.fieldnames or not all(
        column in reader.fieldnames for column in required_columns
    ):
        raise ValueError("Manifest columns do not match expected format.")

    records = list(reader)

if not records:
    raise ValueError("Manifest is empty.")

print("Manifest records:", len(records))


# ==========================================
# 3. CALCULATE DATASET STATISTICS
# ==========================================

class_counts = defaultdict(Counter)
source_counts = defaultdict(Counter)

for record in records:
    split = record["Split"].strip()
    class_name = record["Class"].strip()
    source = record["Source"].strip()

    class_counts[class_name][split] += 1
    source_counts[source][split] += 1

classes = sorted(class_counts.keys())

total_images = len(records)
total_classes = len(classes)

train_total = sum(
    class_counts[c]["Train"] for c in classes
)

validation_total = sum(
    class_counts[c]["Validation"] for c in classes
)

unique_hashes = len({
    record["SHA256"].strip()
    for record in records
})

train_classes = sum(
    1 for c in classes if class_counts[c]["Train"] > 0
)

validation_classes = sum(
    1 for c in classes if class_counts[c]["Validation"] > 0
)

print("Total images:", total_images)
print("Total classes:", total_classes)
print("Train images:", train_total)
print("Validation images:", validation_total)


# ==========================================
# 4. CREATE WORKBOOK
# ==========================================

wb = Workbook()

overview = wb.active
overview.title = "Dataset Overview"

distribution = wb.create_sheet("Class Distribution")
source_sheet = wb.create_sheet("Source Analysis")
imbalance = wb.create_sheet("Class Imbalance")
manifest_sheet = wb.create_sheet("Complete Manifest")
cleaning = wb.create_sheet("Data Cleaning Summary")


# ==========================================
# 5. PROFESSIONAL STYLING
# ==========================================

dark_blue = "17365D"
medium_blue = "4472C4"
light_blue = "D9EAF7"
light_green = "E2F0D9"
light_red = "FCE4D6"
white = "FFFFFF"
grey = "E7E6E6"

thin_border = Border(
    bottom=Side(style="thin", color="D9E1F2")
)


def style_title(sheet, title, subtitle=None):
    sheet.sheet_view.showGridLines = False

    sheet.merge_cells("A1:F1")
    cell = sheet["A1"]
    cell.value = title
    cell.font = Font(
        name="Arial",
        size=18,
        bold=True,
        color=white
    )
    cell.fill = PatternFill(
        "solid",
        fgColor=dark_blue
    )
    cell.alignment = Alignment(
        horizontal="center",
        vertical="center"
    )

    sheet.row_dimensions[1].height = 34

    if subtitle:
        sheet.merge_cells("A2:F2")
        sheet["A2"] = subtitle
        sheet["A2"].font = Font(
            italic=True,
            color="666666",
            size=10
        )
        sheet["A2"].alignment = Alignment(
            horizontal="center"
        )


def style_header(sheet, row=1):
    for cell in sheet[row]:
        cell.font = Font(bold=True, color=white)
        cell.fill = PatternFill(
            "solid",
            fgColor=medium_blue
        )
        cell.alignment = Alignment(
            horizontal="center",
            vertical="center"
        )


def add_table(sheet, table_name, start_row, end_row, end_col):
    if end_row <= start_row:
        return

    reference = (
        f"A{start_row}:"
        f"{get_column_letter(end_col)}{end_row}"
    )

    table = Table(
        displayName=table_name,
        ref=reference
    )

    table.tableStyleInfo = TableStyleInfo(
        name="TableStyleMedium2",
        showFirstColumn=False,
        showLastColumn=False,
        showRowStripes=True,
        showColumnStripes=False
    )

    sheet.add_table(table)


def auto_width(sheet, maximum=55):
    for column in sheet.columns:
        letter = get_column_letter(column[0].column)

        max_length = 0

        for cell in column:
            value = str(cell.value or "")
            max_length = max(max_length, len(value))

        sheet.column_dimensions[letter].width = min(
            max_length + 3,
            maximum
        )


# ==========================================
# 6. DATASET OVERVIEW
# ==========================================

style_title(
    overview,
    "CropCareAI - Dataset Overview",
    "Final combined and cleaned crop health image dataset"
)

overview.append(["Metric", "Value"])

overview_data = [
    ("Total Images", total_images),
    ("Total Classes", total_classes),
    ("Training Images", train_total),
    ("Validation Images", validation_total),
    (
        "Training Percentage",
        round(train_total / total_images * 100, 2)
    ),
    (
        "Validation Percentage",
        round(validation_total / total_images * 100, 2)
    ),
    ("Classes in Training", train_classes),
    ("Classes in Validation", validation_classes),
    ("Unique SHA256 Hashes", unique_hashes),
    ("Dataset Directory", DATASET_DIR),
    ("Report Generated", datetime.now().strftime("%d-%m-%Y %H:%M:%S"))
]

for item in overview_data:
    overview.append(list(item))

style_header(overview, 3)
overview.freeze_panes = "A4"
overview.column_dimensions["A"].width = 30
overview.column_dimensions["B"].width = 65

# Overview title occupies rows 1 and 2.
# Row 3 is the header.


# ==========================================
# 7. CLASS DISTRIBUTION
# ==========================================

distribution.append([
    "Class",
    "Train Images",
    "Validation Images",
    "Total Images",
    "Train Percentage",
    "Validation Percentage"
])

for class_name in classes:
    train_count = class_counts[class_name]["Train"]
    val_count = class_counts[class_name]["Validation"]
    class_total = train_count + val_count

    distribution.append([
        class_name,
        train_count,
        val_count,
        class_total,
        round(train_count / class_total * 100, 2),
        round(val_count / class_total * 100, 2)
    ])

distribution.append([
    "GRAND TOTAL",
    train_total,
    validation_total,
    total_images,
    round(train_total / total_images * 100, 2),
    round(validation_total / total_images * 100, 2)
])

style_header(distribution, 1)
distribution.freeze_panes = "A2"

for cell in distribution[distribution.max_row]:
    cell.font = Font(bold=True)
    cell.fill = PatternFill("solid", fgColor=light_green)

add_table(
    distribution,
    "ClassDistributionTable",
    1,
    total_classes + 1,
    6
)

# Grand total is kept outside the Excel table.


# ==========================================
# 8. SOURCE ANALYSIS
# ==========================================

source_sheet.append([
    "Source",
    "Train Images",
    "Validation Images",
    "Total Images"
])

for source in sorted(source_counts.keys()):
    train_count = source_counts[source]["Train"]
    val_count = source_counts[source]["Validation"]

    source_sheet.append([
        source,
        train_count,
        val_count,
        train_count + val_count
    ])

source_sheet.append([
    "GRAND TOTAL",
    train_total,
    validation_total,
    total_images
])

style_header(source_sheet, 1)
source_sheet.freeze_panes = "A2"

for cell in source_sheet[source_sheet.max_row]:
    cell.font = Font(bold=True)
    cell.fill = PatternFill("solid", fgColor=light_green)

add_table(
    source_sheet,
    "SourceAnalysisTable",
    1,
    source_sheet.max_row - 1,
    4
)


# ==========================================
# 9. CLASS IMBALANCE REPORT
# ==========================================

imbalance.append([
    "Class",
    "Train Images",
    "Validation Images",
    "Total Images",
    "Image Count Category"
])

for class_name in sorted(
    classes,
    key=lambda c: (
        class_counts[c]["Train"] +
        class_counts[c]["Validation"]
    )
):
    train_count = class_counts[class_name]["Train"]
    val_count = class_counts[class_name]["Validation"]
    total = train_count + val_count

    if total < 50:
        category = "Very Low (<50)"
    elif total < 100:
        category = "Low (50-99)"
    elif total < 500:
        category = "Moderate (100-499)"
    else:
        category = "Higher (500+)"

    imbalance.append([
        class_name,
        train_count,
        val_count,
        total,
        category
    ])

style_header(imbalance, 1)
imbalance.freeze_panes = "A2"

for row in imbalance.iter_rows(min_row=2):
    if row[3].value < 50:
        for cell in row:
            cell.fill = PatternFill(
                "solid",
                fgColor=light_red
            )

add_table(
    imbalance,
    "ClassImbalanceTable",
    1,
    imbalance.max_row,
    5
)


# ==========================================
# 10. COMPLETE IMAGE MANIFEST
# ==========================================

manifest_sheet.append(required_columns)

for record in records:
    manifest_sheet.append([
        record["Split"],
        record["Class"],
        record["Source"],
        record["Original_Path"],
        record["SHA256"]
    ])

style_header(manifest_sheet, 1)
manifest_sheet.freeze_panes = "A2"

add_table(
    manifest_sheet,
    "CompleteManifestTable",
    1,
    manifest_sheet.max_row,
    5
)


# ==========================================
# 11. DATA CLEANING SUMMARY
# ==========================================

style_title(
    cleaning,
    "CropCareAI - Data Cleaning Summary",
    "Dataset preparation and verification record"
)

cleaning.append(["Cleaning Activity", "Result / Details"])

cleaning_data = [
    ("Crop 1 valid images scanned", 15201),
    ("Crop 2 valid images scanned", 13324),
    ("Total valid input files", 28525),
    ("Exact cross-dataset duplicate groups identified", 3160),
    ("Verified class mappings applied", 6),
    ("Conflicting images excluded during preparation", 0),
    ("Final unique images", total_images),
    ("Final classes", total_classes),
    ("Train images", train_total),
    ("Validation images", validation_total),
    (
        "Cleaning method",
        "SHA256 exact duplicate detection"
    ),
    (
        "Similar but non-identical images",
        "Retained"
    ),
    (
        "Original datasets",
        "Preserved; combined dataset created separately"
    ),
    (
        "Split method",
        "Class-wise 80/20 split"
    ),
    (
        "Verification",
        "Train and Validation class names checked"
    )
]

for item in cleaning_data:
    cleaning.append(list(item))

style_header(cleaning, 3)
cleaning.freeze_panes = "A4"
cleaning.column_dimensions["A"].width = 48
cleaning.column_dimensions["B"].width = 75

# ==========================================
# 12. FINAL FORMATTING
# ==========================================

for sheet in wb.worksheets:

    sheet.sheet_properties.pageSetUpPr.fitToPage = True

    if sheet.title not in [
        "Dataset Overview",
        "Data Cleaning Summary"
    ]:
        auto_width(sheet)

    for row in sheet.iter_rows():
        for cell in row:
            cell.alignment = Alignment(
                vertical="center",
                wrap_text=False
            )
            cell.border = thin_border

    sheet.sheet_view.zoomScale = 90


# ==========================================
# 13. SAVE EXCEL REPORT
# ==========================================

print("\nGenerating Excel report...")

wb.save(OUTPUT_PATH)

print("\n========== REPORT COMPLETED ==========")
print("Total images:", total_images)
print("Total classes:", total_classes)
print("Train images:", train_total)
print("Validation images:", validation_total)
print("Excel report saved at:")
print(OUTPUT_PATH)
print("======================================")
