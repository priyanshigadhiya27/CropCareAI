
import os
import csv
from PIL import Image, ImageDraw

CSV_FILE = r"C:\CropCareAI\conflicting_duplicates.csv"
OUTPUT_FILE = r"C:\CropCareAI\conflict_contact_sheet.jpg"

groups = {}

with open(CSV_FILE, "r", encoding="utf-8-sig") as file:
    reader = csv.DictReader(file)

    for row in reader:
        image_hash = row["Hash"]
        groups.setdefault(image_hash, []).append(row)

cards = []

for image_hash, records in groups.items():
    for record in records:
        try:
            img = Image.open(record["Image Path"]).convert("RGB")
            img.thumbnail((220, 180))

            card = Image.new("RGB", (260, 250), "white")
            card.paste(img, ((260 - img.width) // 2, 5))

            draw = ImageDraw.Draw(card)
            draw.text((5, 190), record["Class"][:38], fill="black")
            draw.text((5, 210), record["Split"], fill="blue")

            cards.append((image_hash[:10], card))
        except Exception as error:
            print("Could not open:", record["Image Path"], error)

columns = 3
rows = (len(cards) + columns - 1) // columns

sheet = Image.new("RGB", (columns * 260, rows * 250), "#dddddd")

draw = ImageDraw.Draw(sheet)

for index, (hash_name, card) in enumerate(cards):
    x = (index % columns) * 260
    y = (index // columns) * 250

    sheet.paste(card, (x, y))
    draw.text((x + 5, y + 230), hash_name, fill="red")

sheet.save(OUTPUT_FILE)

print("Total images:", len(cards))
print("Contact sheet saved at:", OUTPUT_FILE)
