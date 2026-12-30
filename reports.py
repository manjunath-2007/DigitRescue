"""In-memory comparison reports for the studio."""
from base64 import b64decode
from io import BytesIO

from reportlab.lib.pagesizes import A4
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen.canvas import Canvas


def comparison_pdf(result: dict) -> bytes:
    output = BytesIO()
    pdf = Canvas(output, pagesize=A4)
    pdf.setTitle("DigitRescue comparison")
    items = result.get("digits") or [result]
    stages = ["original", "preprocessed", "restored"]

    def label(x, y, text, size=11, bold=False, color="#121624"):
        pdf.setFillColor(color)
        pdf.setFont("Helvetica-Bold" if bold else "Helvetica", size)
        pdf.drawString(x, y, text)

    for start in range(0, len(items), 5):
        label(40, 785, "DigitRescue", 18, True, "#304BEB")
        label(40, 740, "Restored prediction   " + result["prediction"], 24, True)
        damage = f"Simulated at {result['strength']}%" if result["synthetic_damage_applied"] else "No added damage"
        label(40, 714, result["damage_label"] + "   /   " + damage)
        label(40, 695, result["classical_filter"], 10)
        for j, heading in enumerate(["Input", "Classical filter", "AI restored"]):
            label(85 + 160*j, 651, heading, 12, True)
        for i, item in enumerate(items[start:start+5]):
            y = 555 - 103*i
            pdf.setStrokeColor("#DFE3EF")
            pdf.line(40, y+83, 552, y+83)
            label(40, y+34, str(start+i+1), 11, True)
            for j, stage in enumerate(stages):
                x = 85 + 160*j
                data = item[stage]
                png = BytesIO(b64decode(data["image"].split(",")[1]))
                pdf.drawImage(ImageReader(png), x, y+6, 62, 62)
                label(x+72, y+39, str(data["digit"]), 18, True, "#304BEB")
                label(x+72, y+17, f"{data['confidence']:.2f}%")
        label(40, 83, "Percentages show model confidence for each digit. Check the result against your input.", 10)
        label(40, 60, f"Page {start//5+1} of {(len(items)+4)//5}", 9)
        pdf.showPage()
    pdf.save()
    return output.getvalue()
