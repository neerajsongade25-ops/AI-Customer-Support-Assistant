import csv
import os
from fpdf import FPDF

os.makedirs("data", exist_ok=True)


def create_products_csv():
    rows = [
        [
            "sku", "product_name", "category", "price",
            "battery_or_capacity", "water_resistance", "key_features", "in_the_box",
        ],
        [
            "AT-SW-X2", "AeroPulse Smartwatch X2", "Wearables", "$249",
            "Up to 10 days standard, 3 days with Always-On Display",
            "5 ATM (safe for swimming up to 50m, not for scuba diving)",
            "Heart rate monitor, SpO2 sensor, built-in GPS, NFC payments, iOS 16+ and Android 12+",
            "Smartwatch X2, magnetic USB-C puck, 2 silicone straps (S/M and M/L)",
        ],
        [
            "AT-EB-PRO", "SoundCore Pro Wireless Earbuds", "Audio", "$129",
            "8 hours per charge, 32 hours with case (10-min fast charge = 2 hours)",
            "IPX5 (sweat and light rain resistant, do not submerge)",
            "Active Noise Cancellation (ANC), Transparency Mode, Bluetooth 5.4 multipoint",
            "Earbuds, wireless charging case, USB-C cable, 4 sizes of silicone ear tips",
        ],
        [
            "AT-VB-20K", "VoltBank 20K Portable Charger", "Accessories", "$59",
            "20,000 mAh / 74Wh (charges a phone 4x, FAA carry-on approved)",
            "None (keep dry)",
            "65W USB-C Power Delivery for laptops and phones, plus one 18W USB-A port",
            "VoltBank 20K power bank, 100W USB-C to USB-C cable, travel pouch",
        ],
        [
            "AT-CH-65W", "AeroCharge 65W GaN Wall Adapter", "Accessories", "$39",
            "65W max total output across 2 USB-C ports and 1 USB-A port",
            "None (indoor use only)",
            "Foldable prongs, GaN thermal protection, compatible with MacBook and USB-C laptops",
            "AeroCharge 65W adapter, quick start guide",
        ],
        [
            "AT-KB-75M", "AeroKey 75 Wireless Mechanical Keyboard", "Peripherals", "$149",
            "4,000 mAh battery (up to 120 hours backlight off, 25 hours RGB on)",
            "None (not spill-proof)",
            "Hot-swappable tactile switches, tri-mode (Bluetooth 5.3, 2.4GHz dongle, USB-C)",
            "AeroKey 75 keyboard, 2.4GHz USB receiver, braided USB-C cable, keycap puller",
        ],
    ]

    with open("data/products.csv", "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(rows)
    print("Created data/products.csv (5 products)")


def create_policies_pdf():
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)

    # Page 1: Returns & Shipping
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 14)
    pdf.cell(0, 10, "AeroTech Company Policies Handbook", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", size=11)

    page_1_text = (
        "Policy 1: Return and Refund Policy\n"
        "Customers can return any unopened or gently used product within 30 days of delivery "
        "for a full refund. Every return requires an authorization code starting with RMA-2026 "
        "requested through support@aerotech.example. Items must include all original accessories "
        "and packaging. Return shipping is free for defective items; a $7.99 restocking and "
        "shipping label fee applies to non-defective returns. Refunds are processed back to the "
        "original payment method within 5 to 7 business days after inspection. Final-sale and "
        "clearance items are not eligible for returns.\n\n"
        "Policy 2: Shipping Policy\n"
        "Standard Shipping takes 3 to 5 business days and is free on orders over $75 (otherwise $5.99). "
        "Express Shipping takes 1 to 2 business days for a flat fee of $14.99. Orders placed before "
        "2:00 PM EST ship the same business day. We currently ship to the United States, Canada, "
        "and the United Kingdom."
    )
    pdf.multi_cell(0, 7, page_1_text)

    # Page 2: Warranty & Bulk Discounts
    pdf.add_page()
    pdf.set_font("Helvetica", size=11)
    page_2_text = (
        "Policy 3: Warranty Policy\n"
        "All AeroTech electronics include a 1-year limited manufacturer warranty covering hardware "
        "defects and battery failure below 80% capacity. The warranty does not cover accidental "
        "drops, screen cracks, or water damage outside the product's rated water resistance. "
        "To file a warranty claim, email support@aerotech.example with your order number, SKU, "
        "and a photo of the defect.\n\n"
        "Policy 4: Bulk and Corporate Orders\n"
        "Businesses purchasing 10 or more units of any AeroTech product qualify for a 15% volume "
        "discount using corporate checkout code BIZ-15. Bulk orders ship via freight within 4 to 6 "
        "business days and include dedicated account support."
    )
    pdf.multi_cell(0, 7, page_2_text)

    pdf.output("data/policies.pdf")
    print("Created data/policies.pdf (2 pages)")


if __name__ == "__main__":
    create_products_csv()
    create_policies_pdf()