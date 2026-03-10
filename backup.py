import requests
import os
from dotenv import load_dotenv
import time

load_dotenv()

AUTH_TOKEN = os.getenv("AUTH_TOKEN")
BASE_URL = os.getenv("BASE_URL")
gen_start = time.perf_counter()
# NO ML needed - just smart filtering
def get_discount_products():
    """Get products with discounts (original_price exists)"""

    try:

        response = requests.get(
            f"{BASE_URL}/api/service/selected-supermarket-products/",
            headers={"authorization": f"Bearer {AUTH_TOKEN}"},
            
        )

        
        products = response.json()
        
        # Filter only discounted items
        discounted = [
            p for p in products 
            if p['original_price'] is not None
        ]

    
        
        # Calculate discount percentage
        for p in discounted:
            p['discount_pct'] = round(
                (1 - p['price'] / p['original_price']) * 100
            )
        
        # Sort by discount (biggest first)
        discounted.sort(key=lambda x: x['discount_pct'], reverse=True)
        
        return discounted  # Top 50 deals only
    except Exception as e:
        print(f"Error fetching products: {e}")
        return []




if __name__ == "__main__":
    gen_start = time.perf_counter()
    deals = get_discount_products()
    print(f"Found {len(deals)} discounted products", end="\n\n")
    for d in deals[:100]:
        print(f"{d['name']} - {d['price']} (was {d['original_price']}, {d['discount_pct']}% off)", end="\n")
        print(f"Product ID: {d['id']}")
    
    print("\n\n")
    print(f"Time for get discount products in {time.perf_counter() - gen_start:.2f} seconds", end="\n\n")