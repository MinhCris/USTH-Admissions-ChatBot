import os
import requests
from bs4 import BeautifulSoup
from urllib.parse import urljoin, urlparse
import time
import logging
from pathlib import Path
import re
import PyPDF2
import io
import google.generativeai as genai
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Configure Gemini
genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

class USTHCrawler:
    def __init__(self, base_url, output_dir):
        self.base_url = base_url
        self.output_dir = Path(output_dir)
        self.visited_urls = set()
        self.session = requests.Session()
        self.session.headers.update({
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
        })
        
        # Create output directories
        self.text_dir = self.output_dir / 'text'
        self.pdf_dir = self.output_dir / 'pdfs'
        self.text_dir.mkdir(parents=True, exist_ok=True)
        self.pdf_dir.mkdir(parents=True, exist_ok=True)

    def is_valid_url(self, url):
        """Check if URL belongs to the target domain."""
        parsed_base = urlparse(self.base_url)
        parsed_url = urlparse(url)
        return parsed_url.netloc == parsed_base.netloc

    def download_pdf(self, url, filename):
        """Download PDF file and save it."""
        try:
            response = self.session.get(url, stream=True)
            if response.status_code == 200:
                filepath = self.pdf_dir / filename
                with open(filepath, 'wb') as f:
                    f.write(response.content)
                logger.info(f"Downloaded PDF: {filename}")
                return True
        except Exception as e:
            logger.error(f"Error downloading PDF {url}: {str(e)}")
        return False

    def extract_text_from_pdf(self, pdf_path):
        """Extract text from PDF file."""
        try:
            with open(pdf_path, 'rb') as file:
                reader = PyPDF2.PdfReader(file)
                text = ""
                for page in reader.pages:
                    text += page.extract_text() + "\n"
                return text
        except Exception as e:
            logger.error(f"Error extracting text from PDF {pdf_path}: {str(e)}")
            return ""

    def process_text_with_gemini(self, text):
        """Process text using Gemini model."""
        try:
            model = genai.GenerativeModel('gemini-2.0-flash-lite')
            response = model.generate_content(
                f"Please clean and format the following text, preserving all important information:\n\n{text}"
            )
            return response.text
        except Exception as e:
            logger.error(f"Error processing text with Gemini: {str(e)}")
            return text

    def save_text_content(self, url, content, title):
        """Save text content to file."""
        try:
            # Process content with Gemini
            processed_content = self.process_text_with_gemini(content)
            
            # Create a valid filename from the title
            filename = re.sub(r'[^\w\s-]', '', title).strip()
            filename = re.sub(r'[-\s]+', '-', filename)
            filepath = self.text_dir / f"{filename}.txt"
            
            with open(filepath, 'w', encoding='utf-8') as f:
                f.write(f"URL: {url}\n")
                f.write(f"Title: {title}\n")
                f.write("="*80 + "\n")
                f.write(processed_content)
            logger.info(f"Saved text content: {filename}")
        except Exception as e:
            logger.error(f"Error saving text content for {url}: {str(e)}")

    def crawl_page(self, url):
        """Crawl a single page and extract content."""
        if url in self.visited_urls:
            return
        
        self.visited_urls.add(url)
        logger.info(f"Crawling: {url}")

        try:
            response = self.session.get(url)
            if response.status_code != 200:
                logger.warning(f"Failed to fetch {url}: Status code {response.status_code}")
                return

            soup = BeautifulSoup(response.text, 'html.parser')
            
            # Extract title
            title = soup.title.string if soup.title else "Untitled"
            
            # Extract main content
            main_content = soup.find('main') or soup.find('div', class_='content') or soup.body
            if main_content:
                content = main_content.get_text(separator='\n', strip=True)
                self.save_text_content(url, content, title)

            # Find and download PDFs
            for link in soup.find_all('a', href=True):
                href = link['href']
                if href.lower().endswith('.pdf'):
                    pdf_url = urljoin(url, href)
                    pdf_filename = os.path.basename(urlparse(pdf_url).path)
                    if self.download_pdf(pdf_url, pdf_filename):
                        # Extract text from downloaded PDF
                        pdf_path = self.pdf_dir / pdf_filename
                        pdf_text = self.extract_text_from_pdf(pdf_path)
                        if pdf_text:
                            self.save_text_content(pdf_url, pdf_text, f"PDF_{pdf_filename}")

            # Find and crawl sub-links
            for link in soup.find_all('a', href=True):
                href = link['href']
                full_url = urljoin(url, href)
                if self.is_valid_url(full_url) and full_url not in self.visited_urls:
                    time.sleep(1)  # Be nice to the server
                    self.crawl_page(full_url)

        except Exception as e:
            logger.error(f"Error crawling {url}: {str(e)}")

    def start_crawling(self):
        """Start the crawling process."""
        logger.info("Starting crawling process...")
        self.crawl_page(self.base_url)
        logger.info("Crawling completed!")

if __name__ == "__main__":
    BASE_URL = "https://usth.edu.vn/en/"
    OUTPUT_DIR = "USTH_data"
    
    crawler = USTHCrawler(BASE_URL, OUTPUT_DIR)
    crawler.start_crawling()
