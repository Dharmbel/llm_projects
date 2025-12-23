#WEBSCRAPER WITH PLAYWRIGHT
# Install required packages if needed:
# %pip install streamlit playwright openai bs4 loguru nest_asyncio
# !playwright install
# Install required packages if needed:
# pip install streamlit playwright openai bs4 loguru
# playwright install

import asyncio
import os
from bs4 import BeautifulSoup
from dotenv import load_dotenv
from openai import OpenAI
from playwright.async_api import async_playwright
from loguru import logger
import streamlit as st

# --- Load environment variables ---
load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# --- Prompts ---
system_prompt = (
    "You are an expert assistant with deep knowledge of global immigration law "
    "and procedures."
)

user_prompt = (
    "Focus on the global immigration laws. Summarize the immigration pathway for an "
    "immigrant, outlining steps required"
    "toward obtaining long-term residence, and citizenship by naturalisation if available. "
    "Include key requirements, timelines, and critical conditions, advise if that country does not give citizenship.\n\n"
)

# --- Helpers ---
def messages_for(url, content):
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": f"{user_prompt}\nURL: {url}\nContent:\n{content}"}
    ]

def clean_content(html):
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "img", "input", "nav", "footer"]):
        tag.decompose()
    return soup.get_text(separator="\n", strip=True)

# --- Fetch website content using Playwright with retries ---
async def fetch_page_content(url, retries=3):
    for attempt in range(retries):
        try:
            async with async_playwright() as p:
                browser = await p.chromium.launch(
                    headless=True,
                    args=['--disable-blink-features=AutomationControlled', '--no-sandbox']
                )
                context = await browser.new_context(
                    user_agent='Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) '
                               'AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36',
                    viewport={'width': 1920, 'height': 1080},
                )
                page = await context.new_page()
                
                # Navigate page
                await page.goto(url, wait_until='domcontentloaded', timeout=120000)
                await page.wait_for_selector('body', timeout=15000)
                
                html_content = await page.content()
                await context.close()
                await browser.close()
                
                text_content = clean_content(html_content)
                logger.info(f"Fetched content from {url}")
                return text_content
        except Exception as e:
            logger.warning(f"Attempt {attempt+1} failed for {url}: {e}")
            if attempt == retries - 1:
                logger.error(f"All retries failed for {url}")
                return f"Could not fetch content from {url}. Please provide a general overview."
            await asyncio.sleep(2)

# --- Summarization ---
async def summarize_url(url):
    content = await fetch_page_content(url)
    try:
        # Run OpenAI call in a separate thread to avoid blocking
        response = await asyncio.to_thread(
            lambda: client.responses.create(
                model="gpt-4.1-mini",
                input=messages_for(url, content)
            )
        )
        return response.output_text
    except Exception as e:
        logger.error(f"OpenAI summarization failed for {url}: {e}")
        return "Summarization failed."

# --- Streamlit UI ---
st.title("🌍 Global Immigration Summarizer")
st.write("Enter a URL of an immigration website to get a summarized overview.")

url_input = st.text_input("Website URL", "")

if st.button("Summarize") and url_input:
    with st.spinner("Fetching content and summarizing..."):
        summary = asyncio.run(summarize_url(url_input))
        st.markdown(f"### Summary for {url_input}\n\n{summary}")
