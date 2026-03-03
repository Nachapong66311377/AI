import os
import time
import json
from dotenv import load_dotenv
from google import genai
from google.genai import errors

load_dotenv()

# ตรวจสอบว่ามี API Key หรือยัง
api_key = os.getenv("GOOGLE_API_KEY")
if not api_key:
    raise ValueError("กรุณาตั้งค่า GOOGLE_API_KEY ในไฟล์ .env")

client = genai.Client(api_key=api_key)

def extract_keywords(topic: str, max_retries=3):
    """
    ฟังก์ชันดึง Keyword พร้อมระบบ Retry เมื่อเจอ Error 429
    """
    prompt = f"""
    You are a keyword extraction system.
    Extract 3-7 important research keywords.
    Return ONLY a JSON array.
    No explanation.
    Topic: {topic}
    """

    for attempt in range(max_retries):
        try:
            response = client.models.generate_content(
                model="gemini-2.0-flash",
                contents=prompt,
            )
            return json.loads(response.text)
        
        except errors.ClientError as e:
            # ตรวจสอบว่าเป็น Error 429 (Rate Limit) หรือไม่
            if e.code == 429:
                wait_time = (2 ** attempt)  # Exponential backoff: รอ 1, 2, 4 วินาที...
                print(f"ติด Rate Limit! รอ {wait_time} วินาที ก่อนลองใหม่ (ครั้งที่ {attempt + 1})")
                time.sleep(wait_time)
            else:
                print(f"เกิดข้อผิดพลาดอื่น: {e}")
                break
        except Exception as e:
            print(f"เกิดข้อผิดพลาดในการแปลง JSON: {e}")
            break
            
    return []

if __name__ == "__main__":
    topic = "AI for medical image diagnosis using deep learning"
    keywords = extract_keywords(topic)
    print(keywords)