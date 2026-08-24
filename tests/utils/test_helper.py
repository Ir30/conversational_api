import unittest
import os
import tempfile
import pytest
from unittest.mock import patch, Mock, MagicMock
import sys

# Mock langchain modules
sys.modules['langchain_core'] = MagicMock()
sys.modules['langchain_core.documents'] = MagicMock()
sys.modules['langchain_core.documents.Document'] = MagicMock()
sys.modules['langchain_community'] = MagicMock()
sys.modules['langchain_community.document_loaders'] = MagicMock()
sys.modules['langchain_community.document_loaders.PyPDFLoader'] = MagicMock()
sys.modules['langchain_community.document_loaders.Docx2txtLoader'] = MagicMock()
sys.modules['langchain_community.document_loaders.UnstructuredExcelLoader'] = MagicMock()

from src.utils.helper import input_sanitize, allowed_file, load_document
from langchain_core.documents import Document

class TestHelper(unittest.TestCase):
    def test_input_sanitize_basic(self):
        """Test basic string sanitization"""
        test_cases = [
            ("Hello, World!", "Hello, World!"),  # Basic case
            ("Hello   World", "Hello World"),    # Multiple spaces
            ("Hello!!!World", "Hello!World"),    # Multiple punctuation
            ("Hello@#%*World", "HelloWorld"),    # Special characters (not including allowed ones)
            ("  Hello  ", "Hello"),              # Leading/trailing spaces
        ]
        
        for input_str, expected in test_cases:
            with self.subTest(input=input_str):
                result = input_sanitize(input_str)
                self.assertEqual(result, expected)

    def test_input_sanitize_special_cases(self):
        """Test sanitization with special cases"""
        test_cases = [
            ("Price: $100.00", "Price: $100.00"),  # Allowed special chars
            ("File-name_123", "File-name_123"),    # Allowed special chars
            ("Q&A Session", "Q&A Session"),        # Ampersand
            ("(Hello)", "(Hello)"),                # Parentheses
            ("Semi;colon", "Semi;colon"),         # Semicolon
        ]
        
        for input_str, expected in test_cases:
            with self.subTest(input=input_str):
                result = input_sanitize(input_str)
                self.assertEqual(result, expected)

    def test_input_sanitize_punctuation(self):
        """Test handling of multiple punctuation marks"""
        test_cases = [
            ("Hello,,,,World", "Hello,World"),
            ("Stop....Now", "Stop.Now"),
            ("Why????", "Why?"),
            ("Hello--World", "Hello-World"),
        ]
        
        for input_str, expected in test_cases:
            with self.subTest(input=input_str):
                result = input_sanitize(input_str)
                self.assertEqual(result, expected)

    def test_allowed_file(self):
        """Test file extension validation"""
        valid_files = [
            "document.pdf",
            "data.xlsx",
            "report.docx",
            "sheet.xls",
            "TEST.PDF",  # Test case sensitivity
            "test.XLSX",
            "notes.txt",  # TXT file support
            "README.TXT",  # Test case sensitivity for txt
        ]
        
        invalid_files = [
            "image.jpg",
            "script.py",
            "nodotfile",
            ".htaccess",
            "",
        ]
        
        for filename in valid_files:
            with self.subTest(filename=filename):
                self.assertTrue(allowed_file(filename))
                
        for filename in invalid_files:
            with self.subTest(filename=filename):
                self.assertFalse(allowed_file(filename))

    @patch('src.utils.helper.PyPDFLoader')
    def test_load_document_pdf(self, mock_pdf_loader):
        """Test loading PDF document"""
        # Setup mock
        mock_doc = MagicMock()
        mock_doc.page_content = "Test PDF content"
        mock_loader_instance = Mock()
        mock_loader_instance.load.return_value = [mock_doc]
        mock_pdf_loader.return_value = mock_loader_instance
        
        # Create a temporary file
        with tempfile.NamedTemporaryFile(suffix='.pdf', delete=False) as temp_file:
            temp_file.write(b"Fake PDF content")
            temp_path = temp_file.name
        
        try:
            # Test
            result = load_document(temp_path)
            
            # Verify
            self.assertEqual(len(result), 1)
            self.assertEqual(result[0].page_content, "Test PDF content")
            mock_pdf_loader.assert_called_once_with(temp_path)
            mock_loader_instance.load.assert_called_once()
        finally:
            # Cleanup
            os.unlink(temp_path)

    @patch('src.utils.helper.Docx2txtLoader')
    def test_load_document_docx(self, mock_docx_loader):
        """Test loading DOCX document"""
        # Setup mock
        mock_doc = MagicMock()
        mock_doc.page_content = "Test DOCX content"
        mock_loader_instance = Mock()
        mock_loader_instance.load.return_value = [mock_doc]
        mock_docx_loader.return_value = mock_loader_instance
        
        # Create a temporary file
        with tempfile.NamedTemporaryFile(suffix='.docx', delete=False) as temp_file:
            temp_file.write(b"Fake DOCX content")
            temp_path = temp_file.name
        
        try:
            # Test
            result = load_document(temp_path)
            
            # Verify
            self.assertEqual(len(result), 1)
            self.assertEqual(result[0].page_content, "Test DOCX content")
            mock_docx_loader.assert_called_once_with(temp_path)
            mock_loader_instance.load.assert_called_once()
        finally:
            # Cleanup
            os.unlink(temp_path)

    @patch('src.utils.helper.UnstructuredExcelLoader')
    def test_load_document_excel(self, mock_excel_loader):
        """Test loading Excel document"""
        # Test both xlsx and xls
        for extension in ['.xlsx', '.xls']:
            with self.subTest(extension=extension):
                # Setup mock
                mock_doc = MagicMock()
                mock_doc.page_content = f"Test Excel content{extension}"
                mock_loader_instance = Mock()
                mock_loader_instance.load.return_value = [mock_doc]
                mock_excel_loader.return_value = mock_loader_instance
                
                # Create a temporary file
                with tempfile.NamedTemporaryFile(suffix=extension, delete=False) as temp_file:
                    temp_file.write(b"Fake Excel content")
                    temp_path = temp_file.name
                
                try:
                    # Test
                    result = load_document(temp_path)
                    
                    # Verify
                    self.assertEqual(len(result), 1)
                    self.assertEqual(result[0].page_content, f"Test Excel content{extension}")
                    mock_excel_loader.assert_called_with(temp_path, mode='elements', encoding='utf-8')
                    mock_loader_instance.load.assert_called_once()
                finally:
                    # Cleanup
                    os.unlink(temp_path)

    def test_load_document_txt_case_insensitive(self):
        """Test loading TXT document with uppercase extension"""
        test_content = "Test content for TXT file."
        
        # Create a temporary file with uppercase extension
        with tempfile.NamedTemporaryFile(suffix='.TXT', delete=False, mode='w', encoding='utf-8') as temp_file:
            temp_file.write(test_content)
            temp_path = temp_file.name
        
        try:
            # Test
            result = load_document(temp_path)
            
            # Verify
            self.assertEqual(len(result), 1)
            self.assertEqual(result[0].page_content, test_content)
            self.assertEqual(result[0].metadata["source"], temp_path)
        finally:
            # Cleanup
            os.unlink(temp_path)

    def test_load_document_txt_empty_file(self):
        """Test loading empty TXT document"""
        # Create an empty temporary file
        with tempfile.NamedTemporaryFile(suffix='.txt', delete=False, mode='w', encoding='utf-8') as temp_file:
            temp_path = temp_file.name
        
        try:
            # Test
            result = load_document(temp_path)
            
            # Verify
            self.assertEqual(len(result), 1)
            self.assertEqual(result[0].page_content, "")
            self.assertEqual(result[0].metadata["source"], temp_path)
        finally:
            # Cleanup
            os.unlink(temp_path)

    def test_load_document_txt_special_characters(self):
        """Test loading TXT document with special characters"""
        test_content = "Special chars: @#$%^&*()_+-=[]{}|;':,.<>?/\\`~\nUnicode: café, naïve, 日本語"
        
        # Create a temporary file
        with tempfile.NamedTemporaryFile(suffix='.txt', delete=False, mode='w', encoding='utf-8') as temp_file:
            temp_file.write(test_content)
            temp_path = temp_file.name
        
        try:
            # Test
            result = load_document(temp_path)
            
            # Verify
            self.assertEqual(len(result), 1)
            self.assertEqual(result[0].page_content, test_content)
        finally:
            # Cleanup
            os.unlink(temp_path)

    def test_load_document_unsupported(self):
        """Test loading unsupported document type"""
        with tempfile.NamedTemporaryFile(suffix='.jpg', delete=False) as temp_file:
            temp_file.write(b"Fake image content")
            temp_path = temp_file.name
        
        try:
            result = load_document(temp_path)
            self.assertEqual(result, [])  # Should return empty list for unsupported type
        finally:
            os.unlink(temp_path)

    def test_load_document_txt_missing_file(self):
        """Test loading TXT document that doesn't exist"""
        non_existent_path = "/path/to/non/existent/file.txt"
        
        # Test
        result = load_document(non_existent_path)
        
        # Verify - should return empty list on error
        self.assertEqual(result, [])

    @patch('src.utils.helper.PyPDFLoader')
    def test_load_document_error_handling(self, mock_pdf_loader):
        """Test error handling during document loading"""
        # Setup mock to raise an exception
        mock_loader_instance = Mock()
        mock_loader_instance.load.side_effect = Exception("Test error")
        mock_pdf_loader.return_value = mock_loader_instance
        
        # Create a temporary file
        with tempfile.NamedTemporaryFile(suffix='.pdf', delete=False) as temp_file:
            temp_file.write(b"Fake PDF content")
            temp_path = temp_file.name
        
        try:
            # Test
            result = load_document(temp_path)
            
            # Verify
            self.assertEqual(result, [])  # Should return empty list on error
            mock_pdf_loader.assert_called_once_with(temp_path)
            mock_loader_instance.load.assert_called_once()
        finally:
            # Cleanup
            os.unlink(temp_path)