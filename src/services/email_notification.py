from jinja2 import Environment, FileSystemLoader,TemplateNotFound
from smtplib import SMTP
import smtplib
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from email.mime.base import MIMEBase
from email import encoders
from pathlib import Path
import asyncio

from src.config.config import smtp_host, smtp_port, front_end_url, from_addr, env

import logging
logger = logging.getLogger(__name__)

async def send_notification_email(submission_id: int,email_id: str,document_name: str = "Document",sender_address: str = from_addr, template_name: str = "email_template.html", approval_link: str = None):
    try:
        to_email = [email_id if "@" in email_id else f"{email_id}@verisk.com"]
        template_dir = Path(__file__).resolve().parent.parent.parent / "templates"
        subject=f"Questionnaire Complete: {document_name}"
        if env != "prod":
            subject += f" ({env})"
        jinja_env = Environment(loader=FileSystemLoader(template_dir), autoescape=True)
       
        try:
            template = jinja_env.get_template(template_name)
        except TemplateNotFound as exc:
            logger.error(f"Email template missing: {exc}")
            raise  # Re-raise for background task error tracking
        if approval_link is None:
            APPROVAL_LINK = f"{front_end_url}/security-questionnaire/review-questionnaire/{submission_id}"
        else:
            APPROVAL_LINK = approval_link
        html_body = template.render(submission_id=submission_id, document_name=document_name, APPROVAL_LINK=APPROVAL_LINK)
        
        send_email_security_questionnair(toaddr=to_email,subject=subject,content=html_body,fromaddr=sender_address)
    except Exception as e:
        logger.error(f"Failed to send notification email: {str(e)}")

def send_email_security_questionnair(toaddr, subject, content, body_type='html', fromaddr=from_addr, attachments=None, ccaddr=[]):
    try:
        with smtplib.SMTP(smtp_host, smtp_port) as server:
            msg = MIMEMultipart()
            msg['From'] = fromaddr
            msg['To'] = ', '.join(toaddr)
            msg['Cc'] = ', '.join(ccaddr)
            msg['Subject'] = subject
            toaddrs = toaddr + ccaddr
            msg.attach(MIMEText(content, body_type))
 
            if attachments:
                for attachment in attachments:
                    part = MIMEBase('application', 'octet-stream')
                    part.set_payload(attachment['file'].read())
                    encoders.encode_base64(part)
                    part.add_header('Content-Disposition', f'attachment; filename={attachment["filename"]}')
                    msg.attach(part)
 
            server.ehlo()
            server.starttls()
            server.ehlo()
            text = msg.as_string()
            server.sendmail(fromaddr, toaddrs, text)
            logger.info(f"Email sent to {toaddr} and {ccaddr}")
    except Exception as e:
        raise e
 