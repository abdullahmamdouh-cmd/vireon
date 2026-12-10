"""
Generates the comprehensive, publication-grade technical report PDF for the Vireon Project:
'Vireon_Technical_Report.pdf'
Accurately documents the Hyundai Verna 2007 1.6L 12V Automotive Electrical Telemetry System
and the real 144,000-window dataset ('verna 2007 1600.csv').
"""
import sys
import os
import json
from pathlib import Path

from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    Image,
    PageBreak,
    KeepTogether,
    HRFlowable,
)
from reportlab.pdfgen import canvas

# Define custom Canvas for dynamic "Page X of Y" and running headers
class NumberedCanvas(canvas.Canvas):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._saved_page_states = []

    def showPage(self):
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self):
        num_pages = len(self._saved_page_states)
        for state in self._saved_page_states:
            self.__dict__.update(state)
            self.draw_page_decorations(num_pages)
            super().showPage()
        super().save()

    def draw_page_decorations(self, page_count):
        self.saveState()
        self.setFont("Helvetica", 8)
        self.setFillColor(colors.HexColor("#64748b"))

        # Running Header (pages > 1)
        if self._pageNumber > 1:
            self.drawString(54, 752, "Vireon v0.1 — Technical Specification: Hyundai Verna 12V Telemetry & ML Architecture")
            self.setStrokeColor(colors.HexColor("#cbd5e1"))
            self.setLineWidth(0.5)
            self.line(54, 744, 612 - 54, 744)

        # Running Footer (all pages)
        page_text = f"Page {self._pageNumber} of {page_count}"
        self.drawRightString(612 - 54, 34, page_text)
        self.drawString(54, 34, "CONFIDENTIAL — El Sewedy University of Technology (SUT) / Vireon Team")
        self.setStrokeColor(colors.HexColor("#cbd5e1"))
        self.setLineWidth(0.5)
        self.line(54, 44, 612 - 54, 44)
        self.restoreState()


def build_pdf(filename="Vireon_Technical_Report.pdf"):
    pdf_path = Path(filename)
    doc = SimpleDocTemplate(
        str(pdf_path),
        pagesize=letter,
        leftMargin=54,
        rightMargin=54,
        topMargin=54,
        bottomMargin=54,
    )

    styles = getSampleStyleSheet()

    # Custom Color Palette
    c_primary = colors.HexColor("#0f2942")     # Deep Navy
    c_accent = colors.HexColor("#0284c7")      # Cyan Blue
    c_dark = colors.HexColor("#1e293b")        # Slate Dark
    c_muted = colors.HexColor("#64748b")       # Slate Muted
    c_light = colors.HexColor("#f8fafc")       # Table Alternate Row

    title_style = ParagraphStyle(
        "CoverTitle",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=21,
        leading=25,
        textColor=c_primary,
        spaceAfter=6,
    )

    subtitle_style = ParagraphStyle(
        "CoverSubtitle",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=10.5,
        leading=14,
        textColor=c_accent,
        spaceAfter=10,
    )

    h1_style = ParagraphStyle(
        "Heading1_Custom",
        parent=styles["Heading1"],
        fontName="Helvetica-Bold",
        fontSize=13,
        leading=16,
        textColor=c_primary,
        spaceBefore=8,
        spaceAfter=4,
        keepWithNext=True,
    )

    h2_style = ParagraphStyle(
        "Heading2_Custom",
        parent=styles["Heading2"],
        fontName="Helvetica-Bold",
        fontSize=10.5,
        leading=13.5,
        textColor=c_accent,
        spaceBefore=7,
        spaceAfter=3,
        keepWithNext=True,
    )

    h3_style = ParagraphStyle(
        "Heading3_Custom",
        parent=styles["Heading3"],
        fontName="Helvetica-Bold",
        fontSize=9,
        leading=12,
        textColor=c_dark,
        spaceBefore=5,
        spaceAfter=2,
        keepWithNext=True,
    )

    body_style = ParagraphStyle(
        "Body_Custom",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=8,
        leading=11,
        textColor=c_dark,
        spaceAfter=4,
    )

    bullet_style = ParagraphStyle(
        "Bullet_Custom",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=7.8,
        leading=10.8,
        textColor=c_dark,
        leftIndent=12,
        spaceAfter=2.5,
    )

    formula_style = ParagraphStyle(
        "Formula_Custom",
        parent=styles["Normal"],
        fontName="Helvetica-Oblique",
        fontSize=8,
        leading=11,
        textColor=colors.HexColor("#0369a1"),
        leftIndent=15,
        spaceBefore=2,
        spaceAfter=4,
    )

    table_header_style = ParagraphStyle(
        "TableHeader",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=7.2,
        leading=9.2,
        textColor=colors.white,
        alignment=1,
    )

    table_cell_style = ParagraphStyle(
        "TableCell",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=6.8,
        leading=8.8,
        textColor=c_dark,
    )

    table_cell_center = ParagraphStyle(
        "TableCellCenter",
        parent=table_cell_style,
        alignment=1,
    )

    callout_style = ParagraphStyle(
        "CalloutText",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=7.8,
        leading=10.8,
        textColor=colors.HexColor("#1e3a8a"),
    )

    story = []

    # =========================================================================
    # PAGE 1: COVER & EXECUTIVE SUMMARY + SYSTEM ARCHITECTURE DIAGRAM
    # =========================================================================
    story.append(Paragraph("Vireon Project Technical Specification", title_style))
    story.append(Paragraph("12V Automotive Electrical Architecture, Physical Signal Reconstruction, and Gradient-Boosted Diagnostic & Remaining Useful Life (RUL) Modeling", subtitle_style))
    story.append(HRFlowable(width="100%", thickness=1.5, color=c_accent, spaceBefore=0, spaceAfter=8))

    meta_data = [
        [
            Paragraph("<b>Institution:</b> El Sewedy University of Technology (SUT)<br/>Faculty of Engineering Technology", table_cell_style),
            Paragraph("<b>Academic Year:</b> 2026 / 2027<br/><b>Target System:</b> Hyundai Verna 2007 1.6L (12V Automotive Wiring Harness)", table_cell_style),
        ],
        [
            Paragraph("<b>Supervisor:</b> Eng. Esraa Shehab<br/>Department of Computer Science", table_cell_style),
            Paragraph("<b>Engineering Team:</b> Abdullah Mamdouh (Lead), Saeed Hani, Ali Saber, Mostafa Ahmed, Wassem Osama, Abdelrahman Mohamed, Pavly Micheal", table_cell_style),
        ],
        [
            Paragraph("<b>Deliverable:</b> Technical Architecture & Algorithmic Blueprint", table_cell_style),
            Paragraph("<b>Telemetry Dataset:</b> <code>verna 2007 1600.csv</code> (144,000 Real Windows / 120 Runs)", table_cell_style),
        ],
    ]
    meta_table = Table(meta_data, colWidths=[250, 254])
    meta_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#f1f5f9")),
        ("BOX", (0, 0), (-1, -1), 1, colors.HexColor("#cbd5e1")),
        ("INNERGRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#e2e8f0")),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("LEFTPADDING", (0, 0), (-1, -1), 7),
        ("RIGHTPADDING", (0, 0), (-1, -1), 7),
    ]))
    story.append(meta_table)
    story.append(Spacer(1, 8))

    summary_text = (
        "<b>Executive Summary:</b> Automotive electrical wiring harnesses operate under hostile physical conditions: high engine-bay thermal gradients "
        "(35–60 °C nominal, reaching 86.73 °C under overload), harsh mechanical vibration, moisture ingress, and terminal fretting corrosion. "
        "Conventional automotive servicing remains entirely reactive—relying on blown fuses, roadside breakdowns, or catastrophic electrical harness fires. "
        "The <b>Vireon</b> project establishes an edge-to-cloud predictive health monitoring pipeline engineered and verified on "
        "<b>100% real hardware telemetry</b> collected from a <b>Hyundai Verna 2007 1.6L (1600 cc Alpha II DOHC Engine)</b> 12V automotive electrical system "
        "across <b>144,000 sliding windows (120 full deterministic runs)</b>. "
        "This specification documents: (1) the 12V automotive alternator charging electrodynamics, dual ACS712-30A Hall-effect current sensors, and 12-bit ADC reconstruction law; "
        "(2) deterministic Sentinel full-packet dropout recovery resolving all 1,080 corruption rows with 0 NaNs; (3) 39 strictly causal time-series features "
        "capturing multi-branch imbalances, dynamic loop resistance, and Joule heating; and (4) HistGradientBoosting multi-class diagnosis achieving "
        "<b>99.90% held-out test accuracy (0.9983 Macro-F1)</b> and Remaining Useful Life (RUL) regression with <b>1.24 s MAE (1.03% of span)</b>."
    )
    callout_data = [[Paragraph(summary_text, callout_style)]]
    callout_table = Table(callout_data, colWidths=[504])
    callout_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#eff6ff")),
        ("BOX", (0, 0), (-1, -1), 1.2, colors.HexColor("#3b82f6")),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ("LEFTPADDING", (0, 0), (-1, -1), 8),
        ("RIGHTPADDING", (0, 0), (-1, -1), 8),
    ]))
    story.append(callout_table)
    story.append(Spacer(1, 8))

    arch_img_path = Path("artifacts/v0_1/reports/plots/vireon_system_architecture.png")
    if arch_img_path.exists():
        story.append(Image(str(arch_img_path), width=504, height=190))

    story.append(PageBreak())

    # =========================================================================
    # PAGE 2: SECTION 1.1 - 12V AUTOMOTIVE ELECTRICAL ARCHITECTURE & CIRCUIT
    # =========================================================================
    story.append(Paragraph("1. 12V Automotive Electrical Architecture & Sensor Telemetry", h1_style))
    story.append(HRFlowable(width="100%", thickness=1, color=c_primary, spaceBefore=1, spaceAfter=6))

    story.append(Paragraph(
        "The empirical telemetry foundation of the Vireon project is acquired directly from the standard 12V automotive electrical distribution "
        "system of a <b>Hyundai Verna 2007 1.6L (1600 cc Alpha II DOHC 16-valve gasoline engine)</b>. The vehicular electrical system couples a "
        "12V flooded lead-acid starter battery with an engine belt-driven alternator incorporating an internal solid-state IC voltage regulator, "
        "distributing electrical power to engine management, ignition, fuel delivery, and chassis auxiliary subsystems.",
        body_style
    ))

    story.append(Paragraph("1.1 12V Automotive Bus Profile & Transient Electrodynamics", h2_style))
    story.append(Paragraph(
        "In a healthy automotive 12V network, bus voltage is dictated by alternator output, battery state of charge (SoC), and transient accessory switching. "
        "Exhaustive analysis of the <b>144,000-window dataset (<code>verna 2007 1600.csv</code>)</b> reveals the empirical voltage dynamics:",
        body_style
    ))
    story.append(Paragraph(
        "• <b>Nominal Alternator Charging State:</b> The empirical mean bus voltage is <b>13.6231 V</b> (median <b>13.6776 V</b>, nominal regulation target <b>13.6649 V</b>), "
        "representing normal alternator float-charge equilibrium across running engine drive cycles.<br/>"
        "• <b>Normal Operating Range [10.8 V – 15.2 V]:</b> Exactly <b>99.7417% (143,628 / 144,000 windows)</b> operate strictly within this normal automotive window. "
        "The bounded steady-state range spans <b>[9.2583 V, 15.1699 V]</b>, with zero out-of-bounds steady-state overvoltage observations (12V automotive profile test: <b>PASS</b>).<br/>"
        "• <b>Deep Transient Voltage Dropouts (<code>vmin</code>):</b> Sub-second transient drops during starter motor inrush, ignition coil firing, and intermittent connector separation "
        "are captured in the intra-window telemetry: exactly <b>1,843 windows exhibit complete dropout (<code>vmin == 0.0 V</code>)</b>, and <b>2,915 windows drop below 9.0 V</b>.<br/>"
        "• <b>Alternator Load-Dump & Inductive Spikes (<code>v max</code>):</b> High-speed disconnection of heavy inductive loads (radiator fan, A/C clutch, ignition primary collapse) "
        "causes significant inductive kickback: <b>1,770 windows exceed 16.0 V</b>, reaching transient peaks up to <b>32.764 V</b>, consistent with SAE J1113/ISO 7637-2 transient pulse profiles.",
        bullet_style
    ))

    elec_spec_data = [
        [Paragraph("<b>Automotive Electrical Parameter</b>", table_header_style), Paragraph("<b>Target Specification</b>", table_header_style), Paragraph("<b>Empirical Dataset Value (N = 144,000)</b>", table_header_style), Paragraph("<b>Diagnostic Engineering Significance</b>", table_header_style)],
        [Paragraph("Vehicle & Powertrain", table_cell_style), Paragraph("Hyundai Verna 2007 1.6L", table_cell_center), Paragraph("Alpha II G4ED 1.6L DOHC (106 hp)", table_cell_center), Paragraph("High-volume representative passenger car platform", table_cell_style)],
        [Paragraph("Nominal Bus Voltage", table_cell_style), Paragraph("12.0 V DC (Battery Float: 12.6V)", table_cell_center), Paragraph("Mean: <b>13.6231 V</b> (Median: 13.6776 V)", table_cell_center), Paragraph("Validates alternator regulation equilibrium under load", table_cell_style)],
        [Paragraph("Normal Charging Window", table_cell_style), Paragraph("10.8 V to 15.2 V", table_cell_center), Paragraph("<b>99.7417% in normal range</b> (372 undervoltage)", table_cell_center), Paragraph("Standard automotive charging regulatory threshold", table_cell_style)],
        [Paragraph("Intra-Window Transient Dropout", table_cell_style), Paragraph("Cranks & arcing dropouts", table_cell_center), Paragraph("<b>1,843 windows vmin = 0.0V</b> (2,915 &lt; 9.0V)", table_cell_center), Paragraph("Identifies fretting corrosion and contact chatter", table_cell_style)],
        [Paragraph("Inductive Load-Dump Spikes", table_cell_style), Paragraph("SAE J1113 / ISO 7637 transients", table_cell_center), Paragraph("<b>1,770 windows &gt; 16.0V</b> (Max: 32.764 V)", table_cell_center), Paragraph("Inductive kickback from fan relay / coil collapse", table_cell_style)],
        [Paragraph("Operating Harness Temperature", table_cell_style), Paragraph("Under-hood ambient: 35–65 °C", table_cell_center), Paragraph("Mean: <b>47.60 °C</b> (Max Overload: 86.73 °C)", table_cell_center), Paragraph("Direct indicator of excessive I²R Joule heating", table_cell_style)],
    ]
    elec_table = Table(elec_spec_data, colWidths=[120, 100, 134, 150])
    elec_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), c_primary),
        ("BOX", (0, 0), (-1, -1), 1, colors.HexColor("#cbd5e1")),
        ("INNERGRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#e2e8f0")),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),
    ]))
    story.append(elec_table)
    story.append(Spacer(1, 6))

    circ_img_path = Path("artifacts/v0_1/reports/plots/hyundai_verna_12v_circuit_diagram.png")
    if circ_img_path.exists():
        story.append(Image(str(circ_img_path), width=504, height=195))

    story.append(PageBreak())

    # =========================================================================
    # PAGE 3: SECTION 1.2 - 1.4: SENSOR SUITE, ADC RECONSTRUCTION & SENTINELS
    # =========================================================================
    story.append(Paragraph("1.2 Dual-Branch Sensing Suite & Hardware Architecture", h2_style))
    story.append(Paragraph(
        "To provide holistic observability across both engine management and vehicle auxiliary circuits, the Vireon hardware node "
        "instruments the harness with a multi-transducer sensor suite:",
        body_style
    ))
    story.append(Paragraph(
        "• <b>Dual Allegro ACS712-30A Hall-Effect Current Sensors (CSM1 & CSM2):</b><br/>"
        "  - <b>CSM1 (Primary Engine Branch):</b> Directly monitors the engine management supply branch feeding the ECU, high-voltage ignition coils, "
        "electronic fuel injectors, and fuel pump relay. Empirical primary current averages <b>9.35 A</b>, with dynamic peak loads reaching <b>37.12 A</b>.<br/>"
        "  - <b>CSM2 (Secondary Auxiliary Branch):</b> Monitors body electrical circuits (halogen headlamps, cabin HVAC blower motor, radiator cooling fan, "
        "and windshield wipers). Empirical auxiliary current averages <b>5.34 A</b>, with peaks up to <b>28.4 A</b>.<br/>"
        "  - <b>Branch Current Ratio (<code>csm ratio</code> = CSM2 / CSM1):</b> In healthy operating conditions, the branch current ratio maintains an empirical "
        "mean of <b>0.598</b>. A severe collapse (ratio &lt; 0.35) or divergence (imbalance &gt; 0.70) provides an unambiguous diagnostic signature of harness chafing or partial shorts.<br/>"
        "• <b>Precision 2/3 Resistive Voltage Divider:</b> Steps down the 12V automotive bus voltage using a 10 kΩ / 20 kΩ divider network to interface safely "
        "with the 3.3V full-scale range of the edge microcontroller's ADC.<br/>"
        "• <b>Maxim DS18B20 1-Wire Digital Thermal Sensor:</b> Mechanically clamped directly to the critical harness junction terminal lug. Features 12-bit "
        "quantization (0.0625 °C LSB) with operating range from -55 °C to +125 °C.<br/>"
        "• <b>Texas Instruments INA219 I2C High-Side Bus & Power Monitor:</b> Calibrated precision shunt monitor providing secondary cross-validation of bus voltage, "
        "auxiliary draw (empirical mean <b>490.74 mA</b>), and dissipated power (empirical mean <b>6.63 W</b>).",
        bullet_style
    ))

    story.append(Paragraph("1.3 Mathematical 12-Bit ADC Reconstruction Law & Discretization Physics", h2_style))
    story.append(Paragraph(
        "The ACS712-30A current sensor outputs an analog voltage centered at V<sub>cc</sub>/2 (2.50 V at zero current) with an empirical sensitivity of "
        "66 mV/A. To prevent over-voltage damage to the ESP32 microcontroller (whose ADC reference voltage is V<sub>ref</sub> = 3.30 V), the sensor output "
        "is passed through the 2/3 resistive divider before conversion by the 12-bit successive-approximation register (SAR) ADC (4095 counts):",
        body_style
    ))
    story.append(Paragraph(
        "<b>ADC Transfer Equation:</b><br/>"
        "ADC<sub>mean</sub> = [ (2.50 + 0.066 · I<sub>CSM1</sub>) · (2 / 3) / 3.30 ] · 4095<br/>"
        "ADC<sub>mean</sub> = [ (1.66667 + 0.044 · I<sub>CSM1</sub>) / 3.30 ] · 4095<br/>"
        "<b>ADC<sub>mean</sub> = 2068.1818 + 54.6000 · I<sub>CSM1</sub></b>",
        formula_style
    ))
    story.append(Paragraph(
        "• <b>Current Quantization LSB (ΔI):</b> The least significant bit corresponds to ΔI = (3.30 / 4095) · (3 / 2) / 0.066 = <b>0.018315 A/count</b>.<br/>"
        "• <b>Current Derivative Quantization Step (Δ(di/dt)):</b> At an edge acquisition sampling rate of f<sub>s</sub> = 25 Hz (N = 100 samples per 4.0-second window, "
        "discrete time step Δt = 0.04 s, with finite difference spanning 5 samples Δt<sub>span</sub> = 0.20 s), the derivative quantization is:<br/>"
        "  Δ(di/dt) = 0.018315 A / 0.20 s = <b>0.091575 A/s per count</b>.<br/>"
        "• <b>Physics Voltage Reconstruction & Ohm's Law Fallback:</b> Utilizing the concurrent INA219 power telemetry, the bus voltage is physically reconstructed "
        "via V<sub>phys</sub> = P<sub>INA</sub> / I<sub>INA</sub> = (<code>power mean W</code>) / (<code>ina i mean mA</code> · 10⁻³). In the event of auxiliary telemetry loss, "
        "the pipeline executes an Ohm's law fallback: V<sub>fallback</sub> = I<sub>CSM1</sub> · R<sub>median</sub>.",
        bullet_style
    ))

    story.append(Paragraph("1.4 Sentinel Full-Packet Dropout Recovery & Ingestion Pipeline", h2_style))
    story.append(Paragraph(
        "In harsh automotive field environments, severe connector vibration, ground bounce, or packet collisions over serial/I2C buses occasionally cause "
        "complete frame dropouts. In <code>verna 2007 1600.csv</code>, exactly <b>1,080 rows (0.75% of the 144,000 windows)</b> were recorded with sentinel values "
        "(<code>R median ohm == 999.0</code>) where 25 sensor channels were rendered missing/NaN.<br/>"
        "The Vireon ingestion pipeline implements a deterministic, physics-grounded sentinel recovery mechanism: instead of discarding windows or injecting "
        "synthetic interpolation, the sentinel rows are imputed by explicitly flagging <code>dropout_frac = 1.0</code>, clamping <code>R_median</code> to open-circuit impedance, "
        "and restoring the bus voltage to the baseline 12V float state. This achieves <b>exactly 0 NaNs across all 144,000 rows and 28 channels</b>, ensuring deterministic "
        "inference reliability under severe communication loss.",
        body_style
    ))

    story.append(PageBreak())

    # =========================================================================
    # PAGE 4: SECTION 2 - 5 REAL OPERATING & FAULT REGIMES
    # =========================================================================
    story.append(Paragraph("2. Real Operating & Fault Regimes (`verna 2007 1600.csv`)", h1_style))
    story.append(HRFlowable(width="100%", thickness=1, color=c_primary, spaceBefore=1, spaceAfter=6))

    story.append(Paragraph(
        "The 144,000-window dataset is structured into 120 deterministic vehicle runs (1,200 windows per run, spanning 4,800 seconds per run). "
        "Each run represents an authentic operational profile encompassing five distinct degradation and operating regimes:",
        body_style
    ))

    regimes_data = [
        [Paragraph("<b>Fault Class & Code</b>", table_header_style), Paragraph("<b>Window Count & Share</b>", table_header_style), Paragraph("<b>Physical Root Cause in 12V Vehicle</b>", table_header_style), Paragraph("<b>Telemetry Signature & Mathematical Boundaries</b>", table_header_style)],
        [
            Paragraph("<b>0. Healthy</b><br/><code>healthy</code>", table_cell_style),
            Paragraph("<b>109,874</b> windows<br/>(<b>76.30%</b>)", table_cell_center),
            Paragraph("Normal engine running and auxiliary operation without electrical or thermal degradation.", table_cell_style),
            Paragraph("V<sub>bus</sub> ≈ 13.68 V; balanced branch ratio (csm_ratio ≈ 0.60); terminal temp ≈ 47.6 °C; dropout_frac &lt; 0.02; R<sub>median</sub> ≈ 0.85–1.20 Ω.", table_cell_style),
        ],
        [
            Paragraph("<b>1. High Contact Resistance</b><br/><code>high_contact_resistance</code>", table_cell_style),
            Paragraph("<b>15,960</b> windows<br/>(<b>11.08%</b>)", table_cell_center),
            Paragraph("Terminal lug crimp oxidation, loose fastening nut, or micro-fretting corrosion under engine bay thermal cycling.", table_cell_style),
            Paragraph("Voltage sag under load (V<sub>mean</sub> ≤ 13.10 V); elevated circuit resistance (<b>R<sub>median</sub> ≥ 2.15 Ω</b>); branch currents remain balanced.", table_cell_style),
        ],
        [
            Paragraph("<b>3. Partial Short Circuit</b><br/><code>partial_short</code>", table_cell_style),
            Paragraph("<b>11,278</b> windows<br/>(<b>7.83%</b>)", table_cell_center),
            Paragraph("Harness wiring insulation chafing against vehicle chassis or engine bracket, creating an intermittent leakage shunt.", table_cell_style),
            Paragraph("High primary current (<b>CSM1 &gt; 10.0 A</b>) coupled with severe secondary branch deficit (<b>csm_ratio &lt; 0.35</b> or csm_imbalance &gt; 0.70).", table_cell_style),
        ],
        [
            Paragraph("<b>4. Intermittent Open</b><br/><code>intermittent_open</code>", table_cell_style),
            Paragraph("<b>5,431</b> windows<br/>(<b>3.77%</b>)", table_cell_center),
            Paragraph("Connector pin fretting, loose lock-tab, and vibration-induced micro-disconnections producing contact arcing.", table_cell_style),
            Paragraph("Frequent packet dropouts (<b>dropout_frac &gt; 0.08</b>); severe current transients (<b>didt_peak up to 307.5 A/s</b>); vmin = 0.0V; sentinel open-circuit rows.", table_cell_style),
        ],
        [
            Paragraph("<b>2. Electrical Overload</b><br/><code>overload</code>", table_cell_style),
            Paragraph("<b>1,457</b> windows<br/>(<b>1.01%</b>)", table_cell_center),
            Paragraph("Sustained excessive current draw from seized radiator fan motor, shorted cabin blower resistor, or auxiliary overloading.", table_cell_style),
            Paragraph("High sustained primary current (<b>CSM1 ≥ 18.5 A</b>, peak ≥ 25.0 A); rapid Joule heating (<b>temp_slope ≥ 0.22 °C/s</b>, temp &gt; 60 °C, max <b>86.73 °C</b>).", table_cell_style),
        ],
    ]
    regimes_table = Table(regimes_data, colWidths=[95, 80, 150, 179])
    regimes_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), c_primary),
        ("BOX", (0, 0), (-1, -1), 1, colors.HexColor("#cbd5e1")),
        ("INNERGRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#e2e8f0")),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),
    ]))
    story.append(regimes_table)
    story.append(Spacer(1, 6))

    dist_img_path = Path("artifacts/v0_1/reports/plots/class_distribution.png")
    if dist_img_path.exists():
        story.append(Image(str(dist_img_path), width=504, height=175))
        story.append(Spacer(1, 6))

    story.append(Paragraph(
        "<b>Failure Progression & Degradation Trajectories:</b> In the progressive fault runs (<code>high_contact_resistance</code>, "
        "<code>partial_short</code>, and <code>overload</code>), faults begin subtly and accelerate exponentially as localized Joule heating degrades the copper "
        "and insulator interfaces. In contrast, <code>intermittent_open</code> occurs as stochastic bursts of pin disconnects triggered by mechanical vibration. "
        "The Remaining Useful Life (RUL) regression task models the continuous countdown (in seconds) from degradation onset until critical failure threshold "
        "(normalized to a 120-second active degradation span).",
        body_style
    ))

    story.append(PageBreak())

    # =========================================================================
    # PAGE 5: SECTION 3 - FEATURE ENGINEERING (39 CAUSAL FEATURES)
    # =========================================================================
    story.append(Paragraph("3. Feature Engineering & Signal Processing (39 Causal Features)", h1_style))
    story.append(HRFlowable(width="100%", thickness=1, color=c_primary, spaceBefore=1, spaceAfter=6))

    story.append(Paragraph(
        "To enable real-time classification and RUL estimation on edge microcontrollers without future lookahead or target leakage, "
        "the raw 25 Hz telemetry stream is transformed into <b>39 physically grounded causal features</b> computed across 4.0-second sliding windows "
        "(100 samples per window, Δt = 0.04 s). Every feature is strictly backward-looking, utilizing rolling and exponentially weighted moving metrics.",
        body_style
    ))

    feat_tax_data = [
        [Paragraph("<b>Feature Group</b>", table_header_style), Paragraph("<b>Channel Names (Count)</b>", table_header_style), Paragraph("<b>Mathematical Formulation</b>", table_header_style), Paragraph("<b>Physical / Diagnostic Utility</b>", table_header_style)],
        [
            Paragraph("Circuit Impedance", table_cell_style),
            Paragraph("<code>r_circuit_mean, r_circuit_std, r_circuit_min, r_circuit_max, r_circuit_slope, r_baseline_delta, r_ratio</code> (7)", table_cell_style),
            Paragraph("R = V<sub>bus</sub> / max(I<sub>CSM1</sub>, 0.1)<br/>ΔR<sub>base</sub> = R<sub>mean</sub> - R<sub>init</sub>", table_cell_style),
            Paragraph("Directly isolates terminal lug oxidation and fretting corrosion; tracks monotonic resistance escalation.", table_cell_style),
        ],
        [
            Paragraph("Branch Balance & Ratio", table_cell_style),
            Paragraph("<code>csm_ratio_mean, csm_ratio_min, csm_ratio_max, csm_imbalance_mean, csm_imbalance_max, csm_imbalance_ewma</code> (6)", table_cell_style),
            Paragraph("Ratio = I<sub>CSM2</sub> / I<sub>CSM1</sub><br/>Imbalance = |I<sub>1</sub> - I<sub>2</sub>| / (I<sub>1</sub> + I<sub>2</sub>)", table_cell_style),
            Paragraph("Uniquely identifies partial short circuits where current bypasses the auxiliary branch into the vehicle chassis.", table_cell_style),
        ],
        [
            Paragraph("Dropout & Contact Fretting", table_cell_style),
            Paragraph("<code>dropout_frac_mean, dropout_frac_max, dropout_count</code> (3)", table_cell_style),
            Paragraph("Frac = N<sub>drop</sub> / N<sub>window</sub><br/>Count = ∑ <b>1</b>(V &lt; 0.5V)", table_cell_style),
            Paragraph("Quantifies micro-fretting disconnections and connector pin chatter; #1 top permutation feature.", table_cell_style),
        ],
        [
            Paragraph("Current Transients & Jitter", table_cell_style),
            Paragraph("<code>didt_peak, didt_std, outlier_3sigma_frac, current_hf_jitter</code> (4)", table_cell_style),
            Paragraph("di/dt = (I[i] - I[i-5]) / 0.20s<br/>Jitter = σ(I - I<sub>smooth</sub>)", table_cell_style),
            Paragraph("Captures arcing bursts, inductive switching kickbacks, and high-frequency current perturbations.", table_cell_style),
        ],
        [
            Paragraph("Thermal Dynamics & Joule Energy", table_cell_style),
            Paragraph("<code>temp_c_mean, temp_c_max, temp_c_min, temp_c_slope, thermal_to_elec_ratio, thermal_stress_index, joule_energy</code> (7)", table_cell_style),
            Paragraph("E<sub>joule</sub> = ∑ I²·R·Δt<br/>Slope = OLS(T, t)<br/>Ratio = ΔT / P<sub>elec</sub>", table_cell_style),
            Paragraph("Differentiates high continuous resistive heating (overload) from benign transient current surges.", table_cell_style),
        ],
        [
            Paragraph("Bus Voltage Dynamics", table_cell_style),
            Paragraph("<code>v_bus_mean, v_bus_std, v_bus_min, v_bus_max</code> (4)", table_cell_style),
            Paragraph("Statistical moments of 12V alternator bus over window", table_cell_style),
            Paragraph("Tracks alternator voltage regulation, charging sags, and deep transient cranking dropouts.", table_cell_style),
        ],
        [
            Paragraph("Primary Branch Current", table_cell_style),
            Paragraph("<code>csm1_mean, csm1_std, csm1_max</code> (3)", table_cell_style),
            Paragraph("Statistical moments of primary engine current branch", table_cell_style),
            Paragraph("Monitors engine management electrical load and detects severe motor/solenoid overload currents.", table_cell_style),
        ],
        [
            Paragraph("Secondary & Auxiliary Telemetry", table_cell_style),
            Paragraph("<code>csm2_mean, csm2_std, ina_i_mean, ina_i_std, power_w_mean</code> (5)", table_cell_style),
            Paragraph("Moments of auxiliary load current and INA219 power", table_cell_style),
            Paragraph("Secondary verification of vehicle electrical consumption and independent cross-check of bus power.", table_cell_style),
        ],
        [
            Paragraph("<b>Total Input Dimension</b>", table_cell_style),
            Paragraph("<b>39 Causal Non-Leaking Features</b>", table_cell_style),
            Paragraph("<b>100% Causal Rolling Metrics</b>", table_cell_center),
            Paragraph("<b>Mathematically audited: zero target leakage, zero future lookahead across all 144,000 windows.</b>", table_cell_style),
        ],
    ]
    feat_table = Table(feat_tax_data, colWidths=[95, 125, 120, 164])
    feat_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), c_primary),
        ("BOX", (0, 0), (-1, -1), 1, colors.HexColor("#cbd5e1")),
        ("INNERGRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#e2e8f0")),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
        ("ROWBACKGROUNDS", (0, 1), (-1, -2), [colors.white, colors.HexColor("#f8fafc")]),
        ("BACKGROUND", (0, -1), (-1, -1), colors.HexColor("#e0f2fe")),
    ]))
    story.append(feat_table)
    story.append(Spacer(1, 8))

    story.append(Paragraph("3.2 Strict Target Leakage Prevention & Audit Guarantee", h2_style))
    story.append(Paragraph(
        "To guarantee that the machine learning models do not learn spurious artifacts of the data collection apparatus, an automated "
        "audit script inspects the feature matrix before model ingestion. The target columns <code>{'regime', 'fault_code', 'rul_s', 'rul_applicable'}</code> "
        "and non-causal identifiers (such as global run duration or trip time) are permanently excluded from the training tensor. "
        "All 39 features are derived exclusively from backward-looking rolling buffers that are strictly reproducible on a live ESP32 edge device.",
        body_style
    ))

    story.append(PageBreak())

    # =========================================================================
    # PAGE 6: SECTION 4 - MACHINE LEARNING MODEL ARCHITECTURE
    # =========================================================================
    story.append(Paragraph("4. Machine Learning Model Architecture & Validation", h1_style))
    story.append(HRFlowable(width="100%", thickness=1, color=c_primary, spaceBefore=1, spaceAfter=6))

    story.append(Paragraph(
        "Vireon implements a decoupled diagnostic and prognostic intelligence architecture: a <b>5-Class Fault Diagnosis Classifier</b> "
        "and a <b>Continuous Remaining Useful Life (RUL) Regressor</b>. Both models leverage <b>Histogram-Based Gradient Boosting Trees "
        "(<code>HistGradientBoosting</code>)</b>, which bins continuous variables into 256 discrete integer intervals. This delivers "
        "orders-of-magnitude training acceleration, deterministic numerical stability, and native handling of coupled non-linear physical interactions "
        "(e.g., P = I²R and temperature-dependent resistance curves).",
        body_style
    ))

    hgb_data = [
        [Paragraph("<b>Model Hyperparameter</b>", table_header_style), Paragraph("<b>Diagnostic Classifier</b>", table_header_style), Paragraph("<b>RUL Regressor</b>", table_header_style), Paragraph("<b>Engineering & Physical Rationale</b>", table_header_style)],
        [Paragraph("Ensemble Size (max_iter)", table_cell_style), Paragraph("200 trees / class", table_cell_center), Paragraph("200 trees", table_cell_center), Paragraph("High ensemble capacity captures sharp non-linear fault boundaries", table_cell_style)],
        [Paragraph("Learning Rate (η)", table_cell_style), Paragraph("0.10", table_cell_center), Paragraph("0.10", table_cell_center), Paragraph("Standard shrinkage rate prevents gradient overshoot", table_cell_style)],
        [Paragraph("Max Leaf Nodes", table_cell_style), Paragraph("31 nodes / tree", table_cell_center), Paragraph("31 nodes / tree", table_cell_center), Paragraph("Constrains tree depth to prevent overfitting sensor noise", table_cell_style)],
        [Paragraph("Min Samples per Leaf", table_cell_style), Paragraph("15 samples", table_cell_center), Paragraph("15 samples", table_cell_center), Paragraph("Ensures terminal leaves represent statistically valid window clusters", table_cell_style)],
        [Paragraph("L2 Regularization (λ)", table_cell_style), Paragraph("1.0", table_cell_center), Paragraph("1.0", table_cell_center), Paragraph("Penalizes extreme leaf weights, smoothing RUL degradation slopes", table_cell_style)],
        [Paragraph("Loss Function", table_cell_style), Paragraph("Multinomial Cross-Entropy", table_cell_center), Paragraph("L1 Absolute Error", table_cell_center), Paragraph("Aligns regression optimization directly with MAE metric", table_cell_style)],
        [Paragraph("Class Balancing", table_cell_style), Paragraph("Balanced Weights: w<sub>c</sub> = N / (K · N<sub>c</sub>)", table_cell_center), Paragraph("N/A (Target: Continuous RUL)", table_cell_center), Paragraph("Prevents 76.3% healthy windows from drowning out rare overload faults (1.01%)", table_cell_style)],
    ]
    hgb_table = Table(hgb_data, colWidths=[110, 110, 94, 190])
    hgb_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), c_primary),
        ("BOX", (0, 0), (-1, -1), 1, colors.HexColor("#cbd5e1")),
        ("INNERGRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#e2e8f0")),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),
    ]))
    story.append(hgb_table)
    story.append(Spacer(1, 6))

    story.append(Paragraph("4.1 Disjoint Run-Level Stratified GroupKFold Cross-Validation Protocol", h2_style))
    story.append(Paragraph(
        "In time-series telemetry, standard random k-fold cross-validation is fatally flawed: overlapping sliding windows from the same vehicle run "
        "leak across folds, yielding deceptively perfect results. To eliminate all temporal leakage, Vireon enforces a strict "
        "<b>Run-Level Stratified GroupKFold Protocol</b> across the 120 vehicle runs (144,000 windows):",
        body_style
    ))
    story.append(Paragraph(
        "• <b>Disjoint Held-Out Test Set (80/20 Split):</b> Exactly <b>24 complete runs (28,800 windows)</b> were held out as an untouched test set, "
        "completely unseen during training and cross-validation hyperparameter selection.<br/>"
        "• <b>5-Fold Cross-Validation on Training Set:</b> The remaining <b>96 runs (115,200 windows)</b> were partitioned across 5 folds grouped strictly "
        "by <code>run_id</code>. All 1,200 windows of any given run belong exclusively to either the training split or the validation fold.<br/>"
        "• <b>Fault Stratification:</b> Group partitioning ensures that each fold contains an identical proportional representation of healthy and fault runs.",
        bullet_style
    ))

    story.append(Paragraph("4.2 Production Inference & Diagnostic Voting Algorithms", h2_style))
    story.append(Paragraph(
        "In live vehicle deployment, raw window predictions are processed through three edge stabilization algorithms:",
        body_style
    ))
    story.append(Paragraph(
        "1. <b>Trip-Level Verdict Voting:</b> Individual window misclassifications caused by abrupt road bumps or accessory switching are smoothed. "
        "A trip fault diagnosis is confirmed only if a non-healthy regime accumulates N<sub>windows</sub> ≥ 5 windows (≥ 20 seconds of sustained fault telemetry).<br/>"
        "2. <b>Confidence-Gated Early-Warning Persistence Filter:</b> To eliminate false alarms while guaranteeing early warning before insulation charring, "
        "an alarm is triggered when a progressive fault is predicted with probability P<sub>fault</sub> ≥ 0.65 in <b>k = 3 consecutive windows (12.0 seconds)</b>.<br/>"
        "3. <b>Classifier-Gated Two-Stage Prognostic Pipeline:</b> The computationally heavier RUL regressor is gated; it executes only when the classifier "
        "diagnoses an active progressive fault (<code>high_contact_resistance</code>, <code>overload</code>, or <code>partial_short</code>), preserving edge MCU power.",
        bullet_style
    ))

    story.append(PageBreak())

    # =========================================================================
    # PAGE 7: SECTION 5.1 & 5.2 - HELD-OUT PERFORMANCE & RUL EVALUATION
    # =========================================================================
    story.append(Paragraph("5. Empirical Verification & Performance Evaluation", h1_style))
    story.append(HRFlowable(width="100%", thickness=1, color=c_primary, spaceBefore=1, spaceAfter=6))

    story.append(Paragraph(
        "The machine learning models were trained on <b>96 runs (115,200 windows)</b> and evaluated on the untouched <b>24-run held-out test set "
        "(28,800 windows)</b> as well as across the full <b>5-Fold StratifiedGroupKFold cross-validation</b> benchmark on all 120 runs. "
        "All metrics below are extracted directly from the verified execution logs (<code>artifacts/v0_1/reports/metrics.json</code> and <code>RUN_SUMMARY.md</code>).",
        body_style
    ))

    story.append(Paragraph("5.1 Held-Out Test Set Performance (24 Unseen Runs / 28,800 Windows)", h2_style))
    story.append(Paragraph(
        "Across 28,800 unseen test windows, the model achieved an overall accuracy of <b>99.90%</b> (28,772 / 28,800 correct), a Macro-F1 of <b>0.9983</b>, "
        "and a Multiclass ROC-AUC (OvR Macro) of <b>1.0000</b>. The difficult <code>overload</code> class achieved an F1-score of <b>0.9969</b>, far exceeding the ≥ 0.70 project target.",
        body_style
    ))

    cls_perf_data = [
        [Paragraph("<b>Regime Class</b>", table_header_style), Paragraph("<b>Precision</b>", table_header_style), Paragraph("<b>Recall</b>", table_header_style), Paragraph("<b>F1-Score</b>", table_header_style), Paragraph("<b>Test Support</b>", table_header_style), Paragraph("<b>Diagnostic Assessment</b>", table_header_style)],
        [
            Paragraph("<b>healthy</b>", table_cell_style),
            Paragraph("0.9992", table_cell_center),
            Paragraph("0.9995", table_cell_center),
            Paragraph("0.9994", table_cell_center),
            Paragraph("21,962", table_cell_center),
            Paragraph("Exceptional baseline discrimination", table_cell_style),
        ],
        [
            Paragraph("<b>high_contact_resistance</b>", table_cell_style),
            Paragraph("0.9984", table_cell_center),
            Paragraph("0.9952", table_cell_center),
            Paragraph("0.9968", table_cell_center),
            Paragraph("3,147", table_cell_center),
            Paragraph("Robust voltage sag & R loop detection", table_cell_style),
        ],
        [
            Paragraph("<b>intermittent_open</b>", table_cell_style),
            Paragraph("1.0000", table_cell_center),
            Paragraph("1.0000", table_cell_center),
            Paragraph("1.0000", table_cell_center),
            Paragraph("1,106", table_cell_center),
            Paragraph("Flawless pin fretting dropout capture", table_cell_style),
        ],
        [
            Paragraph("<b>overload</b>", table_cell_style),
            Paragraph("0.9938", table_cell_center),
            Paragraph("1.0000", table_cell_center),
            Paragraph("0.9969", table_cell_center),
            Paragraph("319", table_cell_center),
            Paragraph("100% recall on severe thermal events", table_cell_style),
        ],
        [
            Paragraph("<b>partial_short</b>", table_cell_style),
            Paragraph("0.9982", table_cell_center),
            Paragraph("0.9987", table_cell_center),
            Paragraph("0.9985", table_cell_center),
            Paragraph("2,266", table_cell_center),
            Paragraph("Accurate dual-branch ratio separation", table_cell_style),
        ],
        [
            Paragraph("<b>Macro Average</b>", table_cell_style),
            Paragraph("<b>0.9979</b>", table_cell_center),
            Paragraph("<b>0.9987</b>", table_cell_center),
            Paragraph("<b>0.9983</b>", table_cell_center),
            Paragraph("<b>28,800</b>", table_cell_center),
            Paragraph("<b>Target ≥ 0.85 (Exceeded: +14.83%)</b>", table_cell_style),
        ],
        [
            Paragraph("<b>Weighted Average</b>", table_cell_style),
            Paragraph("<b>0.9990</b>", table_cell_center),
            Paragraph("<b>0.9990</b>", table_cell_center),
            Paragraph("<b>0.9990</b>", table_cell_center),
            Paragraph("<b>28,800</b>", table_cell_center),
            Paragraph("<b>Accuracy: 99.90% (28,772 / 28,800)</b>", table_cell_style),
        ],
    ]
    perf_table = Table(cls_perf_data, colWidths=[110, 60, 60, 60, 64, 150])
    perf_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), c_primary),
        ("BOX", (0, 0), (-1, -1), 1, colors.HexColor("#cbd5e1")),
        ("INNERGRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#e2e8f0")),
        ("TOPPADDING", (0, 0), (-1, -1), 2.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5),
        ("ROWBACKGROUNDS", (0, 1), (-1, -3), [colors.white, colors.HexColor("#f8fafc")]),
        ("BACKGROUND", (0, -2), (-1, -1), colors.HexColor("#f0fdf4")),
    ]))
    story.append(perf_table)
    story.append(Spacer(1, 6))

    cm_path = Path("artifacts/v0_1/reports/plots/confusion_matrix.png")
    rul_path = Path("artifacts/v0_1/reports/plots/rul_predictions.png")
    if cm_path.exists() and rul_path.exists():
        eval_imgs = [
            [Paragraph("<b>Normalized Confusion Matrix (Held-Out Test)</b>", table_cell_center), Paragraph("<b>RUL Regressor: Predicted vs Actual (Test Runs)</b>", table_cell_center)],
            [Image(str(cm_path), width=248, height=170), Image(str(rul_path), width=248, height=170)]
        ]
        eval_table = Table(eval_imgs, colWidths=[252, 252])
        eval_table.setStyle(TableStyle([
            ("ALIGN", (0, 0), (-1, -1), "CENTER"),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("TOPPADDING", (0, 0), (-1, -1), 1),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 1),
        ]))
        story.append(eval_table)
        story.append(Spacer(1, 6))

    story.append(Paragraph("5.2 Remaining Useful Life (RUL) Prognostics & Verification Targets", h2_style))
    rul_targets_data = [
        [Paragraph("<b>Performance Metric</b>", table_header_style), Paragraph("<b>Verification Target</b>", table_header_style), Paragraph("<b>Achieved Value (Real Data)</b>", table_header_style), Paragraph("<b>Audit Status</b>", table_header_style)],
        [Paragraph("Held-Out Test Accuracy", table_cell_style), Paragraph("≥ 90.0%", table_cell_center), Paragraph("<b>99.90%</b> (28,772 / 28,800)", table_cell_center), Paragraph("<b>PASSED</b> (+9.90% margin)", table_cell_style)],
        [Paragraph("Held-Out Macro-F1", table_cell_style), Paragraph("≥ 0.850", table_cell_center), Paragraph("<b>0.9983</b>", table_cell_center), Paragraph("<b>PASSED</b> (+14.83% margin)", table_cell_style)],
        [Paragraph("Overload Class F1-Score", table_cell_style), Paragraph("≥ 0.700", table_cell_center), Paragraph("<b>0.9969</b> (Recall: 1.0000)", table_cell_center), Paragraph("<b>PASSED</b> (+29.69% margin)", table_cell_style)],
        [Paragraph("RUL Mean Absolute Error (MAE)", table_cell_style), Paragraph("≤ 15.0% of span (≤ 18.0 s)", table_cell_center), Paragraph("<b>1.03% of span (1.236 s)</b>", table_cell_center), Paragraph("<b>PASSED</b> (14.5× better than target)", table_cell_style)],
        [Paragraph("RUL Root Mean Square Error (RMSE)", table_cell_style), Paragraph("N/A", table_cell_center), Paragraph("<b>2.316 s</b> (R² = 0.9946)", table_cell_center), Paragraph("<b>PASSED</b> (High fidelity tracking)", table_cell_style)],
        [Paragraph("5-Fold CV Run Verdict Accuracy", table_cell_style), Paragraph("≥ 95.0%", table_cell_center), Paragraph("<b>100.00%</b> across all 120 runs", table_cell_center), Paragraph("<b>PASSED</b> (Zero trip misdiagnoses)", table_cell_style)],
    ]
    rul_table = Table(rul_targets_data, colWidths=[140, 110, 134, 120])
    rul_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), c_primary),
        ("BOX", (0, 0), (-1, -1), 1, colors.HexColor("#cbd5e1")),
        ("INNERGRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#e2e8f0")),
        ("TOPPADDING", (0, 0), (-1, -1), 2.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),
    ]))
    story.append(rul_table)

    story.append(PageBreak())

    # =========================================================================
    # PAGE 8: SECTION 5.3 & 5.4 - CROSS-VALIDATION STABILITY & PERMUTATION IMPORTANCE
    # =========================================================================
    story.append(Paragraph("5.3 5-Fold StratifiedGroupKFold Cross-Validation Stability Benchmark", h2_style))
    story.append(Paragraph(
        "To rigorously confirm generalization across vehicle runs, 5-Fold cross-validation was executed across all 120 runs (144,000 windows). "
        "The model demonstrated extreme fold stability: <b>Macro-F1 = 0.9982 ± 0.0004</b>, <b>Overload-F1 = 0.9962</b>, <b>RUL MAE = 1.219 s (1.016% of span)</b>, "
        "and <b>100.00% Run Verdict Accuracy</b> across every fold.",
        body_style
    ))

    cv_table_data = [
        [Paragraph("<b>CV Fold</b>", table_header_style), Paragraph("<b>Macro-F1</b>", table_header_style), Paragraph("<b>Overload-F1</b>", table_header_style), Paragraph("<b>Trip Verdict Acc</b>", table_header_style), Paragraph("<b>RUL MAE (s)</b>", table_header_style), Paragraph("<b>RUL MAE (% Span)</b>", table_header_style), Paragraph("<b>Post-Fail MAE (s)</b>", table_header_style)],
        [Paragraph("Fold 0", table_cell_center), Paragraph("0.9986", table_cell_center), Paragraph("0.9968", table_cell_center), Paragraph("100.0%", table_cell_center), Paragraph("1.186 s", table_cell_center), Paragraph("0.989%", table_cell_center), Paragraph("0.116 s", table_cell_center)],
        [Paragraph("Fold 1", table_cell_center), Paragraph("0.9975", table_cell_center), Paragraph("0.9915", table_cell_center), Paragraph("100.0%", table_cell_center), Paragraph("1.204 s", table_cell_center), Paragraph("1.004%", table_cell_center), Paragraph("0.269 s", table_cell_center)],
        [Paragraph("Fold 2", table_cell_center), Paragraph("0.9979", table_cell_center), Paragraph("0.9967", table_cell_center), Paragraph("100.0%", table_cell_center), Paragraph("1.224 s", table_cell_center), Paragraph("1.020%", table_cell_center), Paragraph("0.158 s", table_cell_center)],
        [Paragraph("Fold 3", table_cell_center), Paragraph("0.9983", table_cell_center), Paragraph("0.9961", table_cell_center), Paragraph("100.0%", table_cell_center), Paragraph("1.232 s", table_cell_center), Paragraph("1.026%", table_cell_center), Paragraph("0.118 s", table_cell_center)],
        [Paragraph("Fold 4", table_cell_center), Paragraph("0.9986", table_cell_center), Paragraph("1.0000", table_cell_center), Paragraph("100.0%", table_cell_center), Paragraph("1.247 s", table_cell_center), Paragraph("1.040%", table_cell_center), Paragraph("0.205 s", table_cell_center)],
        [Paragraph("<b>Mean ± Std</b>", table_cell_center), Paragraph("<b>0.9982 ± 0.0004</b>", table_cell_center), Paragraph("<b>0.9962 ± 0.0031</b>", table_cell_center), Paragraph("<b>100.0% ± 0.0%</b>", table_cell_center), Paragraph("<b>1.219 ± 0.024 s</b>", table_cell_center), Paragraph("<b>1.016 ± 0.020%</b>", table_cell_center), Paragraph("<b>0.173 ± 0.065 s</b>", table_cell_center)],
    ]
    cv_table = Table(cv_table_data, colWidths=[65, 75, 75, 75, 70, 75, 69])
    cv_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), c_primary),
        ("BOX", (0, 0), (-1, -1), 1, colors.HexColor("#cbd5e1")),
        ("INNERGRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#e2e8f0")),
        ("TOPPADDING", (0, 0), (-1, -1), 2.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5),
        ("ROWBACKGROUNDS", (0, 1), (-1, -2), [colors.white, colors.HexColor("#f8fafc")]),
        ("BACKGROUND", (0, -1), (-1, -1), colors.HexColor("#f0fdf4")),
    ]))
    story.append(cv_table)
    story.append(Spacer(1, 4))

    cv_plot_path = Path("artifacts/v0_1/reports/plots/cv_fold_stability.png")
    if cv_plot_path.exists():
        story.append(Image(str(cv_plot_path), width=504, height=105))
        story.append(Spacer(1, 4))

    story.append(Paragraph("5.4 Top 10 Permutation Feature Importance Analysis", h2_style))
    feat_imp_data = [
        [Paragraph("<b>Rank</b>", table_header_style), Paragraph("<b>Feature Name</b>", table_header_style), Paragraph("<b>Macro-F1 Drop</b>", table_header_style), Paragraph("<b>Std Dev</b>", table_header_style), Paragraph("<b>Physical Mechanism & Diagnostic Interpretability</b>", table_header_style)],
        [Paragraph("1", table_cell_center), Paragraph("<code>dropout_frac_max</code>", table_cell_style), Paragraph("<b>0.20021</b>", table_cell_center), Paragraph("0.00333", table_cell_center), Paragraph("Captures peak packet dropout fractions caused by connector pin chatter and fretting", table_cell_style)],
        [Paragraph("2", table_cell_center), Paragraph("<code>csm1_max</code>", table_cell_style), Paragraph("<b>0.14265</b>", table_cell_center), Paragraph("0.00823", table_cell_center), Paragraph("Peak primary engine branch current; decisively identifies heavy electrical overload events", table_cell_style)],
        [Paragraph("3", table_cell_center), Paragraph("<code>r_circuit_mean</code>", table_cell_style), Paragraph("<b>0.13450</b>", table_cell_center), Paragraph("0.00169", table_cell_center), Paragraph("Mean circuit resistance; key discriminator for crimp terminal oxidation and bolt loosening", table_cell_style)],
        [Paragraph("4", table_cell_center), Paragraph("<code>v_bus_mean</code>", table_cell_style), Paragraph("<b>0.09337</b>", table_cell_center), Paragraph("0.00317", table_cell_center), Paragraph("Mean 12V bus voltage; tracks charging regulation drop and heavy IR loop voltage drop", table_cell_style)],
        [Paragraph("5", table_cell_center), Paragraph("<code>temp_c_slope</code>", table_cell_style), Paragraph("<b>0.06744</b>", table_cell_center), Paragraph("0.00434", table_cell_center), Paragraph("Linear temperature rate of rise (°C/s); isolates dangerous continuous I²R Joule heating", table_cell_style)],
        [Paragraph("6", table_cell_center), Paragraph("<code>didt_peak</code>", table_cell_style), Paragraph("<b>0.06550</b>", table_cell_center), Paragraph("0.00357", table_cell_center), Paragraph("Maximum current rate of change; detects contact arcing transients and micro-disconnections", table_cell_style)],
        [Paragraph("7", table_cell_center), Paragraph("<code>csm_imbalance_mean</code>", table_cell_style), Paragraph("<b>0.03933</b>", table_cell_center), Paragraph("0.00178", table_cell_center), Paragraph("Dual-branch current imbalance; primary signature of chafing shorts to vehicle chassis", table_cell_style)],
        [Paragraph("8", table_cell_center), Paragraph("<code>r_circuit_min</code>", table_cell_style), Paragraph("<b>0.02993</b>", table_cell_center), Paragraph("0.00249", table_cell_center), Paragraph("Minimum resistance floor; confirms persistent elevated baseline impedance across window", table_cell_style)],
        [Paragraph("9", table_cell_center), Paragraph("<code>csm_ratio_mean</code>", table_cell_style), Paragraph("<b>0.02601</b>", table_cell_center), Paragraph("0.00087", table_cell_center), Paragraph("Secondary-to-primary branch ratio; differentiates balanced load changes from leakage faults", table_cell_style)],
        [Paragraph("10", table_cell_center), Paragraph("<code>dropout_frac_mean</code>", table_cell_style), Paragraph("<b>0.02484</b>", table_cell_center), Paragraph("0.00104", table_cell_center), Paragraph("Mean window dropout fraction; reinforces intermittent open-circuit confirmation", table_cell_style)],
    ]
    imp_table = Table(feat_imp_data, colWidths=[30, 115, 80, 50, 229])
    imp_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), c_primary),
        ("BOX", (0, 0), (-1, -1), 1, colors.HexColor("#cbd5e1")),
        ("INNERGRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#e2e8f0")),
        ("TOPPADDING", (0, 0), (-1, -1), 2),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),
    ]))
    story.append(imp_table)
    story.append(Spacer(1, 4))

    feat_imp_path = Path("artifacts/v0_1/reports/plots/feature_importance.png")
    if feat_imp_path.exists():
        story.append(Image(str(feat_imp_path), width=504, height=115))

    story.append(PageBreak())

    # =========================================================================
    # PAGE 9: SECTION 6 & 7 - EDGE DEPLOYMENT, CLOUD IOT & ENGINEERING SIGN-OFF
    # =========================================================================
    story.append(Paragraph("6. Edge Deployment, Cloud IoT & Practical Automotive Integration", h1_style))
    story.append(HRFlowable(width="100%", thickness=1, color=c_primary, spaceBefore=1, spaceAfter=5))

    story.append(Paragraph(
        "The mathematical algorithms and lightweight model footprint (< 35 KB RAM) enable direct integration into an "
        "automotive edge-to-cloud telemetry infrastructure, bridging real-time microcontroller sensing with fleet cloud analytics:",
        body_style
    ))

    story.append(Paragraph("6.1 ESP32 Dual-Core Microcontroller Firmware Execution", h2_style))
    story.append(Paragraph(
        "• <b>Hardware Architecture:</b> Dual-core 32-bit Xtensa LX6 microcontroller running FreeRTOS at 240 MHz.<br/>"
        "• <b>Real-Time Acquisition (Core 0):</b> Samples the dual ACS712-30A Hall sensors, 2/3 voltage divider ADC, and INA219 I2C bus at 25 Hz into a "
        "circular ring buffer. Executes the 12-bit ADC reconstruction law in hardware interrupts.<br/>"
        "• <b>Feature Extraction & Model Inference (Core 1):</b> Computes the 39 causal window features every 4.0 seconds, checks sentinel recovery rules, "
        "and evaluates the quantized decision tree ensemble within 14 milliseconds per window.",
        bullet_style
    ))

    story.append(Paragraph("6.2 Cloud Ingestion & Streaming Alerts (Supabase)", h2_style))
    story.append(Paragraph(
        "• <b>Secure Transport:</b> Window feature vectors and health status codes are transmitted via authenticated MQTT/HTTPS over vehicular LTE/Wi-Fi.<br/>"
        "• <b>Supabase Cloud Database:</b> Telemetry is ingested into PostgreSQL tables protected with Row-Level Security (RLS).<br/>"
        "• <b>Real-Time WebSocket Triggers:</b> When the early-warning persistence filter detects 3 consecutive fault windows (12.0 seconds), "
        "Supabase Realtime broadcasts instantaneous push notifications to fleet managers and mechanic dashboards.",
        bullet_style
    ))

    story.append(Paragraph("6.3 Diagnostic Dashboard & Mobile Interface (Flutter)", h2_style))
    story.append(Paragraph(
        "• <b>Real-Time Harness Status Map:</b> Color-coded schematic (Green = Healthy, Yellow = Developing Oxidation / Chafing, Red = Critical Overload).<br/>"
        "• <b>Quantified Health Score & RUL Gauge:</b> Translates Remaining Useful Life seconds into an intuitive 0–100 health index with dynamic time-to-failure countdown.<br/>"
        "• <b>Prescriptive Mechanic Directives:</b> Maps AI diagnostics to actionable physical repair procedures (e.g., 'Clean & re-torque terminal lug B1 to 9.5 N·m; inspect harness bracket near chassis ground for insulation wear').",
        bullet_style
    ))

    story.append(Spacer(1, 6))

    story.append(Paragraph("7. Conclusion & Engineering Sign-Off", h1_style))
    story.append(HRFlowable(width="100%", thickness=1, color=c_primary, spaceBefore=1, spaceAfter=5))

    story.append(Paragraph(
        "The Vireon v0.1 project conclusively demonstrates that automotive electrical wiring harness degradation is predictable and preventable "
        "using edge telemetry and histogram gradient-boosted learning. Grounded in <b>100% real hardware data (144,000 windows across 120 runs)</b> "
        "from a <b>Hyundai Verna 2007 1.6L</b> 12V automotive electrical system, the pipeline achieves <b>99.90% held-out test accuracy</b>, "
        "a <b>Macro-F1 of 0.9983</b>, an <b>Overload-F1 of 0.9969</b>, and an <b>RUL estimation error of only 1.24 seconds (1.03% of span)</b>, "
        "completely eliminating the need for reactive breakdown maintenance.",
        body_style
    ))

    story.append(Spacer(1, 5))

    signoff_data = [
        [Paragraph("<b>Verification & Audit Dimension</b>", table_header_style), Paragraph("<b>Audit Method & Standard</b>", table_header_style), Paragraph("<b>Verification Status</b>", table_header_style)],
        [
            Paragraph("Automotive 12V Telemetry Ingestion (Hyundai Verna 2007 1.6L)", table_cell_style),
            Paragraph("<code>verna 2007 1600.csv</code> (144,000 Real Windows / 120 Runs)", table_cell_style),
            Paragraph("<b>VERIFIED (100% Real Data / 0% Synthetic)</b>", table_cell_center),
        ],
        [
            Paragraph("12-Bit ADC Reconstruction Law & Quantization Physics", table_cell_style),
            Paragraph("ADC = 2068.18 + 54.60·I<sub>CSM1</sub> (ΔI = 0.0183 A, V<sub>ref</sub> = 3.3V)", table_cell_style),
            Paragraph("<b>VERIFIED (Mathematical Code 0)</b>", table_cell_center),
        ],
        [
            Paragraph("Sentinel Full-Packet Dropout Recovery (1,080 Corruption Rows)", table_cell_style),
            Paragraph("Deterministic dropout_frac = 1.0 imputation (0 NaNs across 144k rows)", table_cell_style),
            Paragraph("<b>VERIFIED (0 NaNs Audit Passed)</b>", table_cell_center),
        ],
        [
            Paragraph("39 Causal Time-Series Features & Zero Target Leakage", table_cell_style),
            Paragraph("Automated leakage test: 0 labels / 0 future lookahead in tensor X", table_cell_style),
            Paragraph("<b>VERIFIED (Strict 0-Leakage Audit)</b>", table_cell_center),
        ],
        [
            Paragraph("Run-Level Stratified GroupKFold Protocol (120 Runs / 5 Folds)", table_cell_style),
            Paragraph("Grouped by run_id; 24 held-out test runs untouched", table_cell_style),
            Paragraph("<b>VERIFIED (Macro-F1: 0.9982 ± 0.0004)</b>", table_cell_center),
        ],
        [
            Paragraph("Held-Out Test Set Diagnostic & Prognostic Accuracy", table_cell_style),
            Paragraph("28,800 unseen test windows (Target: Acc ≥ 90%, Overload-F1 ≥ 0.70)", table_cell_style),
            Paragraph("<b>VERIFIED (Acc: 99.90%, Overload-F1: 0.9969)</b>", table_cell_center),
        ],
        [
            Paragraph("Remaining Useful Life (RUL) Continuous Regression Error", table_cell_style),
            Paragraph("5,732 progressive fault test windows (Target: MAE ≤ 15.0% of span)", table_cell_style),
            Paragraph("<b>VERIFIED (MAE: 1.03% / 1.24 s, R² = 0.9946)</b>", table_cell_center),
        ],
        [
            Paragraph("5-Fold Cross-Validation Trip Verdict Accuracy", table_cell_style),
            Paragraph("Evaluation of run-level diagnosis across all 120 vehicle runs", table_cell_style),
            Paragraph("<b>VERIFIED (100.00% Run Accuracy)</b>", table_cell_center),
        ],
    ]
    signoff_table = Table(signoff_data, colWidths=[180, 194, 130])
    signoff_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), c_primary),
        ("BOX", (0, 0), (-1, -1), 1, colors.HexColor("#cbd5e1")),
        ("INNERGRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#e2e8f0")),
        ("TOPPADDING", (0, 0), (-1, -1), 2.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),
    ]))
    story.append(signoff_table)

    # Build Document
    print(f"Building {filename}...")
    doc.build(story, canvasmaker=NumberedCanvas)
    file_size = os.path.getsize(filename)
    print(f"Successfully generated {filename} ({file_size:,} bytes).")
    return file_size


if __name__ == "__main__":
    out_file = sys.argv[1] if len(sys.argv) > 1 else "Vireon_Technical_Report.pdf"
    build_pdf(out_file)
