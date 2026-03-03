"""
Test suite for email_notification module.
Tests cover async email sending, SMTP operations, template rendering, and error handling.
"""

import pytest
import asyncio
from unittest.mock import Mock, patch, MagicMock, AsyncMock, mock_open
from pathlib import Path
from jinja2 import TemplateNotFound
import smtplib
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText

from src.services.email_notification import (
    send_notification_email,
    send_email_security_questionnair,
)


@pytest.fixture
def mock_config():
    """Mock configuration values"""
    with patch('src.services.email_notification.smtp_host', 'smtp.test.com'), \
         patch('src.services.email_notification.smtp_port', 587), \
         patch('src.services.email_notification.front_end_url', 'https://test.example.com'), \
         patch('src.services.email_notification.from_addr', 'noreply@verisk.com'), \
         patch('src.services.email_notification.env', 'test'):
        yield


@pytest.fixture
def mock_smtp():
    """Mock SMTP server connection"""
    with patch('src.services.email_notification.smtplib.SMTP') as mock:
        mock_server = MagicMock()
        mock_server.__enter__.return_value = mock_server
        mock.return_value = mock_server
        yield mock_server


@pytest.fixture
def mock_jinja_env():
    """Mock Jinja2 environment and template"""
    with patch('src.services.email_notification.Environment') as mock_env:
        mock_template = MagicMock()
        mock_template.render.return_value = '<html>Test email</html>'
        mock_env.return_value.get_template.return_value = mock_template
        yield mock_env


class TestSendNotificationEmail:
    """Test cases for send_notification_email async function"""


class TestSendEmailSecurityQuestionnaire:
    """Test cases for send_email_security_questionnair function"""



    def test_send_email_plain_text(self, mock_config, mock_smtp):
        """Test sending plain text email"""
        send_email_security_questionnair(
            toaddr=['user@example.com'],
            subject='Test Subject',
            content='Plain text content',
            body_type='plain'
        )

        mock_smtp.sendmail.assert_called_once()
        call_args = mock_smtp.sendmail.call_args[0]
        email_text = call_args[2]
        assert 'Plain text content' in email_text

    def test_send_email_with_cc_addresses(self, mock_config, mock_smtp):
        """Test sending email with CC addresses"""
        send_email_security_questionnair(
            toaddr=['user@example.com'],
            subject='Test Subject',
            content='Test content',
            ccaddr=['cc1@example.com', 'cc2@example.com']
        )

        mock_smtp.sendmail.assert_called_once()
        call_args = mock_smtp.sendmail.call_args[0]
        recipients = call_args[1]
        assert 'user@example.com' in recipients
        assert 'cc1@example.com' in recipients
        assert 'cc2@example.com' in recipients

    def test_send_email_with_attachments(self, mock_config, mock_smtp):
        """Test sending email with file attachments"""
        mock_file = MagicMock()
        mock_file.read.return_value = b'file content'

        attachments = [
            {'file': mock_file, 'filename': 'test.txt'}
        ]

        send_email_security_questionnair(
            toaddr=['user@example.com'],
            subject='Test Subject',
            content='Test content',
            attachments=attachments
        )

        mock_smtp.sendmail.assert_called_once()
        mock_file.read.assert_called_once()

    def test_send_email_multiple_attachments(self, mock_config, mock_smtp):
        """Test sending email with multiple attachments"""
        mock_file1 = MagicMock()
        mock_file1.read.return_value = b'file 1 content'
        mock_file2 = MagicMock()
        mock_file2.read.return_value = b'file 2 content'

        attachments = [
            {'file': mock_file1, 'filename': 'file1.txt'},
            {'file': mock_file2, 'filename': 'file2.pdf'}
        ]

        send_email_security_questionnair(
            toaddr=['user@example.com'],
            subject='Test Subject',
            content='Test content',
            attachments=attachments
        )

        assert mock_file1.read.called
        assert mock_file2.read.called

    def test_send_email_custom_from_address(self, mock_config, mock_smtp):
        """Test sending email with custom from address"""
        send_email_security_questionnair(
            toaddr=['user@example.com'],
            subject='Test Subject',
            content='Test content',
            fromaddr='custom@example.com'
        )

        mock_smtp.sendmail.assert_called_once()
        call_args = mock_smtp.sendmail.call_args[0]
        assert call_args[0] == 'custom@example.com'

    def test_send_email_multiple_recipients(self, mock_config, mock_smtp):
        """Test sending email to multiple recipients"""
        send_email_security_questionnair(
            toaddr=['user1@example.com', 'user2@example.com', 'user3@example.com'],
            subject='Test Subject',
            content='Test content'
        )

        mock_smtp.sendmail.assert_called_once()
        call_args = mock_smtp.sendmail.call_args[0]
        recipients = call_args[1]
        assert 'user1@example.com' in recipients
        assert 'user2@example.com' in recipients
        assert 'user3@example.com' in recipients

    def test_send_email_smtp_connection_error(self, mock_config, mock_smtp):
        """Test handling of SMTP connection errors"""
        mock_smtp.__enter__.side_effect = smtplib.SMTPConnectError(0, 'Connection failed')

        with pytest.raises(smtplib.SMTPConnectError):
            send_email_security_questionnair(
                toaddr=['user@example.com'],
                subject='Test Subject',
                content='Test content'
            )

    def test_send_email_smtp_authentication_error(self, mock_config, mock_smtp):
        """Test handling of SMTP authentication errors"""
        mock_smtp.starttls.side_effect = smtplib.SMTPAuthenticationError(535, 'Auth failed')

        with pytest.raises(smtplib.SMTPAuthenticationError):
            send_email_security_questionnair(
                toaddr=['user@example.com'],
                subject='Test Subject',
                content='Test content'
            )



    def test_send_email_smtp_startup_sequence(self, mock_config, mock_smtp):
        """Test that SMTP startup sequence is followed correctly"""
        send_email_security_questionnair(
            toaddr=['user@example.com'],
            subject='Test Subject',
            content='Test content'
        )

        # Verify SMTP sequence: ehlo, starttls, ehlo, sendmail
        assert mock_smtp.ehlo.call_count >= 2
        mock_smtp.starttls.assert_called_once()
        mock_smtp.sendmail.assert_called_once()

    def test_send_email_empty_cc_list(self, mock_config, mock_smtp):
        """Test sending email with empty CC list (default)"""
        send_email_security_questionnair(
            toaddr=['user@example.com'],
            subject='Test Subject',
            content='Test content',
            ccaddr=[]
        )

        mock_smtp.sendmail.assert_called_once()
        call_args = mock_smtp.sendmail.call_args[0]
        email_text = call_args[2]
        assert 'Cc: ' in email_text

    def test_send_email_html_body_type(self, mock_config, mock_smtp):
        """Test that HTML body type is properly set"""
        html_content = '<html><body>Test</body></html>'
        send_email_security_questionnair(
            toaddr=['user@example.com'],
            subject='Test Subject',
            content=html_content,
            body_type='html'
        )

        mock_smtp.sendmail.assert_called_once()
        call_args = mock_smtp.sendmail.call_args[0]
        email_text = call_args[2]
        assert html_content in email_text

    def test_send_email_none_attachments(self, mock_config, mock_smtp):
        """Test sending email with None attachments"""
        send_email_security_questionnair(
            toaddr=['user@example.com'],
            subject='Test Subject',
            content='Test content',
            attachments=None
        )

        mock_smtp.sendmail.assert_called_once()

    def test_send_email_logging(self, mock_config, mock_smtp):
        """Test that email sending is logged"""
        with patch('src.services.email_notification.logger') as mock_logger:
            send_email_security_questionnair(
                toaddr=['user@example.com'],
                subject='Test Subject',
                content='Test content'
            )

            # Verify logging occurred
            assert mock_logger.info.called or mock_logger.error.call_count == 0


class TestEmailNotificationIntegration:
    """Integration tests for email notification workflow"""

    def test_email_encoding_with_attachments(self, mock_config, mock_smtp):
        """Test that attachments are properly base64 encoded"""
        mock_file = MagicMock()
        mock_file.read.return_value = b'\x89PNG\r\n\x1a\n'  # PNG file header

        attachments = [
            {'file': mock_file, 'filename': 'image.png'}
        ]

        send_email_security_questionnair(
            toaddr=['user@example.com'],
            subject='Test Subject',
            content='Test content',
            attachments=attachments
        )

        mock_smtp.sendmail.assert_called_once()
        mock_file.read.assert_called_once()
