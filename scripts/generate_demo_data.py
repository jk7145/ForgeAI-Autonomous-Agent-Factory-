"""
ForgeAI – Demo Data Generator
Synthesizes realistic documents for Demo 1 (HR Policy) and Demo 2 (Ship Spares).

Synthesis prompts are committed here per assignment requirement.
Can also run without LLM by writing the documents directly (--offline mode).

Usage:
  python scripts/generate_demo_data.py --demo hr_policy
  python scripts/generate_demo_data.py --demo ship_spares
  python scripts/generate_demo_data.py --demo both --offline
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import click

# Add parent to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from forgeai.config import cfg
from forgeai.llm import LLMClient


# ─── SYNTHESIS PROMPTS (committed per assignment requirement) ─────────────────

HR_POLICY_PROMPTS = {
    "leave_policy.txt": """
Generate a realistic shore staff HR leave policy document for a maritime company called "OceanAI Shipping Ltd".
Include:
- Annual leave: 25 days per year for employees with <5 years, 30 days for 5+ years
- Sick leave: 10 days per year, requires medical certificate after 3 consecutive days
- Maternity leave: 16 weeks paid, 12 unpaid
- Paternity leave: 2 weeks paid
- Compassionate leave: 5 days for immediate family
- Public holidays: 12 per year, with 3 floating days
- Leave application process: submit via HR portal 2 weeks in advance
- Leave year runs January 1 to December 31
- Maximum 10 days can be carried over to next year
- Contact: hr@oceanai-shipping.com
Format as a formal policy document with sections.
Length: approximately 600 words.
""",
    "code_of_conduct.txt": """
Generate a realistic Code of Conduct document for shore staff at OceanAI Shipping Ltd.
Include:
- Workplace behavior standards (respect, inclusivity, anti-harassment)
- Dress code: business casual Monday-Thursday, smart casual Friday
- Working hours: core hours 9am-5pm, flexible start 7:30am-10am
- Remote work policy: up to 2 days per week after 6 months tenure, requires manager approval
- Confidentiality: employees must sign NDA, cannot discuss vessel positions or cargo with external parties
- Social media: do not post company-sensitive information, no photos of vessels without approval
- Conflicts of interest: must disclose financial interests in competitors
- Disciplinary process: verbal warning → written warning → final warning → dismissal
- Ethics hotline: 1800-ETHICS (available 24/7, anonymous)
- Zero tolerance for: discrimination, harassment, substance use at work, theft
Format as a formal policy document.
Length: approximately 700 words.
""",
    "benefits_guide.txt": """
Generate a comprehensive employee benefits guide for shore staff at OceanAI Shipping Ltd.
Include:
- Health insurance: company pays 80% premium, employee pays 20%, covers self + dependents
- Dental: covered up to $1,500/year
- Vision: covered up to $400/year
- Life insurance: 2x annual salary
- Pension/401k: company matches 5% of salary, vesting after 2 years
- Annual salary review: in March each year
- Performance bonus: up to 15% of annual salary based on KPIs
- Training budget: $2,000 per employee per year
- Gym membership: $50/month subsidy
- Employee assistance program (EAP): free counseling sessions (up to 8 per year)
- Annual health screening: free for all employees
- Transport allowance: $200/month
- Phone allowance: $80/month for manager level and above
- Enrollment period: within 30 days of joining or during open enrollment (October 1-31)
Format as an employee-friendly guide with sections.
Length: approximately 650 words.
""",
}

SHIP_SPARES_PROMPTS = {
    "supplier_catalogue.txt": """
Generate a realistic marine ship spare parts supplier document for "Pacific Marine Supplies Pte Ltd".
Include company overview, product categories, delivery terms, and warranty policies.
Mention:
- Company established 2003, headquartered in Singapore
- ISO 9001:2015 certified
- Product categories: Engine Parts, Navigation Equipment, Safety Equipment, Deck Machinery, Electrical
- Minimum order: USD 500
- Standard delivery: 7-10 business days (Singapore), 14-21 days (international)
- Express delivery: 2-3 business days at 150% surcharge
- Warranty: 12 months on all parts, 24 months on OEM parts
- Returns: within 30 days with original packaging, 15% restocking fee
- Payment: Net 30 for approved accounts, prepayment for new customers
- Technical support: +65-6123-4567, support@pacificmarine.sg
- Emergency hotline: +65-9999-8888 (24/7)
Format as a supplier document.
Length: approximately 500 words.
""",
}

SHIP_SPARES_CSV_DATA = [
    ["part_number", "description", "category", "unit_price_usd", "stock_qty", "lead_time_days", "supplier", "oem_part", "compatibility"],
    ["ENG-001", "Fuel Injector Nozzle Type-A", "Engine Parts", "245.00", "12", "5", "Pacific Marine Supplies", "Yes", "MAN B&W S50ME-C"],
    ["ENG-002", "Piston Ring Set (3-ring)", "Engine Parts", "890.00", "8", "7", "Pacific Marine Supplies", "Yes", "Wartsila 12V46"],
    ["ENG-003", "Turbocharger Bearing Kit", "Engine Parts", "1250.00", "4", "10", "Pacific Marine Supplies", "No", "ABB VTR Series"],
    ["ENG-004", "Fuel Pump Plunger", "Engine Parts", "320.00", "15", "5", "Pacific Marine Supplies", "Yes", "MAN B&W S50ME-C"],
    ["ENG-005", "Cylinder Liner", "Engine Parts", "2800.00", "2", "14", "Pacific Marine Supplies", "Yes", "Wartsila RT-flex96C"],
    ["ENG-006", "Connecting Rod Bearing", "Engine Parts", "175.00", "20", "5", "Pacific Marine Supplies", "No", "Universal"],
    ["ENG-007", "Exhaust Valve Seat", "Engine Parts", "680.00", "6", "8", "Pacific Marine Supplies", "Yes", "MAN B&W"],
    ["NAV-001", "GPS Antenna Marine Grade", "Navigation", "340.00", "10", "7", "Pacific Marine Supplies", "No", "NMEA 2000 compatible"],
    ["NAV-002", "Radar Magnetron 25kW", "Navigation", "1850.00", "3", "14", "Pacific Marine Supplies", "Yes", "JRC JMA-9000 Series"],
    ["NAV-003", "AIS Transponder Class A", "Navigation", "2200.00", "5", "10", "Pacific Marine Supplies", "No", "IMO compliant"],
    ["NAV-004", "Chart Plotter Display 15in", "Navigation", "1400.00", "4", "12", "Pacific Marine Supplies", "No", "NMEA 2000"],
    ["SAF-001", "Immersion Suit Adult Large", "Safety", "280.00", "25", "5", "Pacific Marine Supplies", "No", "SOLAS approved"],
    ["SAF-002", "EPIRB 406MHz", "Safety", "620.00", "8", "7", "Pacific Marine Supplies", "No", "SOLAS/COSPAS-SARSAT"],
    ["SAF-003", "Fire Hose 65mm x 15m", "Safety", "95.00", "30", "3", "Pacific Marine Supplies", "No", "ISO 14557"],
    ["SAF-004", "CO2 Extinguisher 9kg", "Safety", "185.00", "20", "5", "Pacific Marine Supplies", "No", "SOLAS approved"],
    ["SAF-005", "Lifebuoy with Line", "Safety", "75.00", "40", "3", "Pacific Marine Supplies", "No", "SOLAS approved"],
    ["DECK-001", "Windlass Motor 11kW", "Deck Machinery", "3200.00", "2", "21", "Pacific Marine Supplies", "No", "24V DC"],
    ["DECK-002", "Mooring Winch Brake Pad Set", "Deck Machinery", "420.00", "10", "7", "Pacific Marine Supplies", "No", "Universal fit"],
    ["DECK-003", "Anchor Chain 76mm Grade U3", "Deck Machinery", "185.00", "50", "14", "Pacific Marine Supplies", "No", "Per meter"],
    ["ELEC-001", "Main Distribution Panel 24V", "Electrical", "1100.00", "3", "14", "Pacific Marine Supplies", "No", "Marine grade IP65"],
    ["ELEC-002", "Battery Bank 200Ah AGM", "Electrical", "580.00", "8", "7", "Pacific Marine Supplies", "No", "12V deep cycle"],
    ["ELEC-003", "Bilge Pump 2000GPH", "Electrical", "165.00", "15", "5", "Pacific Marine Supplies", "No", "12V/24V"],
    ["ELEC-004", "LED Navigation Light Set", "Electrical", "290.00", "12", "5", "Pacific Marine Supplies", "No", "COLREGS compliant"],
    ["FILT-001", "Fuel Oil Filter Element Fine", "Filters", "45.00", "100", "3", "Pacific Marine Supplies", "No", "10 micron"],
    ["FILT-002", "Lube Oil Filter Cartridge", "Filters", "38.00", "80", "3", "Pacific Marine Supplies", "No", "Various engines"],
    ["FILT-003", "Sea Water Strainer Basket", "Filters", "125.00", "25", "5", "Pacific Marine Supplies", "No", "50mm connection"],
]


# ─── Offline document content (pre-written, no LLM needed) ───────────────────

HR_POLICY_OFFLINE = {
    "leave_policy.txt": """OceanAI Shipping Ltd — Shore Staff Leave Policy
Effective Date: 1 January 2025 | Policy Ref: HR-POL-001 | Version: 3.2

1. PURPOSE
This policy sets out the leave entitlements and procedures for all shore-based employees of OceanAI Shipping Ltd.

2. ANNUAL LEAVE
Employees with less than 5 years of service are entitled to 25 days of annual leave per calendar year.
Employees with 5 or more years of service are entitled to 30 days of annual leave per calendar year.
Leave year runs from 1 January to 31 December.
A maximum of 10 days may be carried forward to the following year; unused leave beyond this will be forfeited.
Leave must be applied for via the HR Portal at least 2 weeks in advance.

3. SICK LEAVE
All employees are entitled to 10 days of paid sick leave per year.
A self-certification form is sufficient for absences of 1–3 consecutive days.
A medical certificate from a registered physician is required for absences exceeding 3 consecutive days.
Sick leave cannot be carried forward.

4. MATERNITY LEAVE
Eligible employees are entitled to 16 weeks of paid maternity leave, followed by up to 12 weeks of unpaid maternity leave.
Employees must notify HR at least 8 weeks before the expected date of delivery.

5. PATERNITY LEAVE
Male employees are entitled to 2 weeks (10 working days) of paid paternity leave within 8 weeks of the child's birth.

6. COMPASSIONATE LEAVE
5 days of paid compassionate leave is granted on the death of an immediate family member (spouse, child, parent, sibling).
3 days for the death of a grandparent or parent-in-law.

7. PUBLIC HOLIDAYS
Employees are entitled to 12 gazetted public holidays per year plus 3 floating holidays.
Floating holidays must be taken within the same calendar year and cannot be carried over.

8. LEAVE APPLICATION PROCESS
Step 1: Log in to the HR Portal (portal.oceanai-hr.com).
Step 2: Select "Apply for Leave" and choose leave type.
Step 3: Enter dates and reason; submit for manager approval.
Step 4: Approval or rejection will be communicated within 3 business days.

9. CONTACT
For questions, contact hr@oceanai-shipping.com or call HR at extension 2200.
""",

    "code_of_conduct.txt": """OceanAI Shipping Ltd — Shore Staff Code of Conduct
Policy Ref: HR-POL-002 | Version: 2.1 | Effective: 1 March 2025

1. PURPOSE
This Code of Conduct establishes the standards of behaviour expected of all shore-based employees.

2. WORKPLACE BEHAVIOUR
All employees must treat colleagues, clients, and visitors with dignity, respect, and professionalism.
Harassment, bullying, and discrimination based on race, gender, age, religion, disability, or sexual orientation are strictly prohibited and constitute grounds for immediate dismissal.

3. DRESS CODE
Monday to Thursday: Business casual (collared shirts, tailored trousers, closed-toe shoes; no jeans or trainers).
Friday: Smart casual (clean jeans permitted; no shorts, flip-flops, or sleeveless tops).
Client-facing days: Business formal regardless of day.

4. WORKING HOURS
Core hours: 9:00 AM to 5:00 PM, Monday to Friday.
Flexible start: Employees may start between 7:30 AM and 10:00 AM and adjust end time accordingly.
Remote work: Eligible after 6 months of tenure. Up to 2 days per week, subject to manager approval and business needs.

5. CONFIDENTIALITY
All employees must sign the company's Non-Disclosure Agreement (NDA) before commencing work.
Vessel positions, cargo details, client contracts, and financial information are strictly confidential.
Disclosure of such information to external parties without written authorisation is a dismissible offence.

6. SOCIAL MEDIA
Do not share company-sensitive information on social media.
Photographs of vessels, cargo, or port operations may not be posted without prior written approval from the Communications department.

7. CONFLICTS OF INTEREST
Employees must disclose any financial interest in a competitor or supplier to the Compliance team within 14 days of the interest arising.

8. DISCIPLINARY PROCESS
Stage 1: Verbal warning (documented).
Stage 2: Written warning (retained on file for 12 months).
Stage 3: Final written warning.
Stage 4: Dismissal (with right of appeal within 10 working days).

9. ETHICS HOTLINE
Employees may report concerns anonymously via the Ethics Hotline: 1800-ETHICS (1800-384427), available 24 hours a day, 7 days a week.

10. ZERO TOLERANCE
The following will result in immediate dismissal without notice: discrimination, sexual harassment, substance use at work, theft or fraud, and wilful damage to company property.

CONTACT: compliance@oceanai-shipping.com | Ext: 3300
""",

    "benefits_guide.txt": """OceanAI Shipping Ltd — Employee Benefits Guide (Shore Staff)
Document Ref: HR-BEN-001 | Updated: January 2025

WELCOME
This guide summarises the comprehensive benefits available to all permanent shore-based employees.

HEALTH INSURANCE
OceanAI covers 80% of the monthly health insurance premium; employees cover the remaining 20%.
Coverage includes the employee plus spouse and up to 3 dependent children.
Dental: covered up to USD 1,500 per year per member.
Vision: covered up to USD 400 per year per member.

LIFE INSURANCE
Group life insurance equal to 2× your annual base salary, effective from day one of employment.

PENSION / RETIREMENT SAVINGS
Company matches 5% of your base salary contributed to the company pension scheme.
Matching contributions vest after 2 years of continuous service.

PERFORMANCE & SALARY REVIEW
Annual salary review conducted each March.
Performance bonus: up to 15% of annual salary, based on individual KPIs and company performance.

PROFESSIONAL DEVELOPMENT
Training budget of USD 2,000 per employee per year for approved courses, certifications, or conferences.
Unused training budget does not carry forward.

WELLNESS BENEFITS
Gym membership subsidy: USD 50 per month reimbursed upon presentation of receipt.
Employee Assistance Programme (EAP): up to 8 free confidential counselling sessions per year.
Annual health screening: fully funded, scheduled each October.

ALLOWANCES
Transport allowance: USD 200 per month.
Phone allowance: USD 80 per month (Manager grade and above).

ENROLLMENT
New employees must enrol in benefits within 30 days of their start date.
Annual open enrollment window: 1–31 October.
Contact hr.benefits@oceanai-shipping.com or Ext 2201 for assistance.
""",
}

SHIP_SPARES_OFFLINE = {
    "supplier_catalogue.txt": """Pacific Marine Supplies Pte Ltd — Product & Service Catalogue
Company Reg: 200312456K | Singapore | ISO 9001:2015 Certified

ABOUT US
Pacific Marine Supplies Pte Ltd was established in 2003 and is headquartered in Singapore.
We supply marine spare parts and equipment to commercial shipping companies, offshore operators, and shipyards across the Asia-Pacific region.
We are ISO 9001:2015 certified for quality management.

PRODUCT CATEGORIES
1. Engine Parts — fuel injectors, piston rings, turbocharger components, cylinder liners, bearings
2. Navigation Equipment — GPS antennas, radar systems, AIS transponders, chart plotters
3. Safety Equipment — immersion suits, EPIRBs, fire hoses, CO2 extinguishers, lifebuoys
4. Deck Machinery — windlass motors, mooring winch parts, anchor chain
5. Electrical — distribution panels, battery banks, bilge pumps, navigation lights
6. Filters — fuel, lube oil, sea water strainers

ORDERING
Minimum order value: USD 500 per order.
Orders can be placed via our online portal (orders.pacificmarine.sg), by email (orders@pacificmarine.sg), or by phone (+65-6123-4567).

DELIVERY TERMS
Standard delivery (Singapore): 7–10 business days.
Standard delivery (International): 14–21 business days.
Express delivery: 2–3 business days at a 150% surcharge on standard shipping rates.
All orders are shipped DDP (Delivered Duty Paid) within Singapore; DAP (Delivered At Place) for international.

WARRANTY
All parts carry a 12-month warranty against manufacturing defects.
OEM (Original Equipment Manufacturer) parts carry a 24-month warranty.
Warranty claims must be submitted within the warranty period with the original invoice and a failure report.

RETURNS & EXCHANGES
Parts may be returned within 30 days of delivery in original, unopened packaging.
A 15% restocking fee applies to all returns.
Defective parts covered under warranty are replaced at no charge.

PAYMENT TERMS
Approved accounts: Net 30 days from invoice date.
New customers: 100% prepayment required for the first three orders.
Accepted payment: wire transfer, credit card (Visa/Mastercard, 2% surcharge).

TECHNICAL SUPPORT
Phone: +65-6123-4567 (Monday–Friday, 8:00 AM – 6:00 PM SGT)
Email: support@pacificmarine.sg
Emergency hotline: +65-9999-8888 (available 24 hours a day, 7 days a week)
""",
}


# ─── Main generator ──────────────────────────────────────────────────────────

@click.command()
@click.option("--demo", type=click.Choice(["hr_policy", "ship_spares", "both"]), default="both")
@click.option("--offline", is_flag=True, help="Write pre-written docs without calling LLM")
def generate(demo: str, offline: bool):
    """Generate demo data for ForgeAI."""
    if demo in ("hr_policy", "both"):
        _generate_hr_policy(offline)
    if demo in ("ship_spares", "both"):
        _generate_ship_spares(offline)
    click.echo("\n✓ Demo data generation complete!")


def _generate_hr_policy(offline: bool):
    out_dir = Path("demo_data/hr_policy")
    out_dir.mkdir(parents=True, exist_ok=True)

    if offline:
        click.echo("\n[HR Policy] Writing pre-written documents (offline mode)...")
        for filename, content in HR_POLICY_OFFLINE.items():
            (out_dir / filename).write_text(content.strip(), encoding="utf-8")
            click.echo(f"  ✓ {filename}")
    else:
        click.echo("\n[HR Policy] Generating documents with LLM...")
        llm = LLMClient()
        for filename, synthesis_prompt in HR_POLICY_PROMPTS.items():
            click.echo(f"  → Generating {filename}...")
            messages = [
                {
                    "role": "system",
                    "content": "You are a professional HR document writer. Write realistic, detailed policy documents.",
                },
                {"role": "user", "content": synthesis_prompt.strip()},
            ]
            content = llm.chat(messages, label=f"synth_{filename}")
            (out_dir / filename).write_text(content, encoding="utf-8")
            click.echo(f"  ✓ {filename} ({len(content)} chars)")

    click.echo(f"[HR Policy] Documents written to {out_dir}/")


def _generate_ship_spares(offline: bool):
    out_dir = Path("demo_data/ship_spares")
    out_dir.mkdir(parents=True, exist_ok=True)

    # Write CSV catalogue (always from pre-defined data)
    csv_path = out_dir / "parts_catalogue.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerows(SHIP_SPARES_CSV_DATA)
    click.echo(f"  ✓ parts_catalogue.csv ({len(SHIP_SPARES_CSV_DATA) - 1} parts)")

    # Write supplier text document
    if offline:
        click.echo("\n[Ship Spares] Writing pre-written documents (offline mode)...")
        for filename, content in SHIP_SPARES_OFFLINE.items():
            (out_dir / filename).write_text(content.strip(), encoding="utf-8")
            click.echo(f"  ✓ {filename}")
    else:
        click.echo("\n[Ship Spares] Generating documents with LLM...")
        llm = LLMClient()
        for filename, synthesis_prompt in SHIP_SPARES_PROMPTS.items():
            click.echo(f"  → Generating {filename}...")
            messages = [
                {
                    "role": "system",
                    "content": "You are a professional B2B document writer for the marine industry.",
                },
                {"role": "user", "content": synthesis_prompt.strip()},
            ]
            content = llm.chat(messages, label=f"synth_{filename}")
            (out_dir / filename).write_text(content, encoding="utf-8")
            click.echo(f"  ✓ {filename} ({len(content)} chars)")

    click.echo(f"[Ship Spares] Documents written to {out_dir}/")


if __name__ == "__main__":
    generate()
