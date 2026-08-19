from io import BytesIO
from html import escape

from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.enums import TA_CENTER
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer
)


def create_pdf_report(report_text):

    buffer = BytesIO()

    document = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=45,
        leftMargin=45,
        topMargin=45,
        bottomMargin=45
    )

    styles = getSampleStyleSheet()

    title_style = styles["Title"]
    title_style.alignment = TA_CENTER

    heading_style = styles["Heading2"]

    body_style = styles["BodyText"]

    story = []


    # --------------------------------------------------
    # PROCESS REPORT LINE BY LINE
    # --------------------------------------------------

    lines = report_text.split("\n")

    for line in lines:

        line = line.strip()

        if not line:
            story.append(
                Spacer(1, 8)
            )
            continue


        # Main title
        if line.startswith("# "):

            text = escape(
                line[2:].strip()
            )

            story.append(
                Paragraph(
                    text,
                    title_style
                )
            )

            story.append(
                Spacer(1, 15)
            )


        # Section heading
        elif line.startswith("## "):

            text = escape(
                line[3:].strip()
            )

            story.append(
                Paragraph(
                    text,
                    heading_style
                )
            )

            story.append(
                Spacer(1, 6)
            )


        # Bullet point
        elif (
            line.startswith("- ")
            or line.startswith("* ")
        ):

            text = escape(
                line[2:].strip()
            )

            story.append(
                Paragraph(
                    "• " + text,
                    body_style
                )
            )

            story.append(
                Spacer(1, 3)
            )


        # Normal text
        else:

            text = escape(line)

            story.append(
                Paragraph(
                    text,
                    body_style
                )
            )

            story.append(
                Spacer(1, 5)
            )


    document.build(story)

    buffer.seek(0)

    return buffer.getvalue()