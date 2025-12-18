import requests
from bs4 import BeautifulSoup
import csv
import os

# Target URL
URL = "https://www.shl.com/products/"
HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/58.0.3029.110 Safari/537.3"}


# Output CSV path (absolute)
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUT_PATH = os.path.join(BASE_DIR, "data", "raw", "shl_public_metadata.csv")


def scrape_shl_products():
    response = requests.get(URL, headers=HEADERS)
    response.raise_for_status()
    soup = BeautifulSoup(response.text, "html.parser")

    # Find assessment cards (structure may change, so selectors may need adjustment)
    products = soup.select(".product-card, .product-tile, .product-listing, .product")
    if not products:
        products = soup.find_all("a", href=True)

    rows = []
    for prod in products:
        name = prod.get_text(strip=True)
        link = prod.get("href")
        # Try to extract more metadata if available
        category = prod.get("data-category") or ""
        use_case = prod.get("data-use-case") or ""
        job_level = prod.get("data-job-level") or ""
        rows.append({
            "assessment_name": name,
            "category": category,
            "use_case": use_case,
            "job_level": job_level,
            "url": link
        })


    # Ensure output directory exists
    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    # Write to CSV
    with open(OUTPUT_PATH, "w", newline='', encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["assessment_name", "category", "use_case", "job_level", "url"])
        writer.writeheader()
        for row in rows:
            writer.writerow(row)

    print(f"Scraped {len(rows)} products. Data saved to {OUTPUT_PATH}")

if __name__ == "__main__":
    scrape_shl_products()
