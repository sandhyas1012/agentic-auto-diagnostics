# FordSense AI Diagnostic System 🚗🧠

FordSense AI is an intelligent, multi-agent diagnostic prototype designed to assist in automotive vehicle repair and analysis. Powered by **CrewAI**, this system leverages advanced Vision Language Models (VLMs) and specialized AI agents to analyze dashboard warning lights, retrieve specific Workshop Manual repair steps through deep web-crawling, and locate nearby certified service centers.

## 🌟 Features
- **Diagnostic Agent**: Analyzes vehicle dashboard warning light images via advanced Vision capabilities to accurately identify potential automotive faults.
- **Technical Researcher**: Automatically crawls the web (using Crawl4AI) for relevant OEM repair guides, OBD-II definitions, and Workshop Manual steps.
- **Service Coordinator**: Uses Geoapify geolocation APIs to find and suggest the nearest verified vehicle dealership/service center based on your location.
- **Local Embedded Memory**: Uses local Qdrant memory instances to log and store historical diagnostic records cleanly and securely.

## 🚀 Quickstart

### Prerequisites
- Python 3.10+
- Conda (Recommended)

### Installation
1. Clone the repository
2. Install the necessary dependencies:
   ```bash
   pip install crewai langchain-google-genai google-generativeai pydantic qdrant-client crawl4ai nest_asyncio pillow requests python-dotenv
   ```
3. Set up your environment variables. Create a `.env` file in the root directory and add your API Keys:
   ```env
   # Required Core APIs
   GOOGLE_API_KEY=your_google_gemini_key
   OPENAI_API_KEY=your_openai_key # If actively using GPT-4o-mini
   GROQ_API_KEY=your_groq_key # If actively using Llama-3 
   GEOAPIFY_API_KEY=your_geoapify_key
   ```
   *(Note: The system natively supports OpenAI, Gemini, or Groq configurations. Adjust the LLM mappings in `main.py` according to your active key).*

## 🛠️ Usage
1. Open `main.py` and modify the `sample_location` and `sample_image_url` variables at the bottom of the script if you wish to run a specific test.
2. Run the platform!
   ```bash
   python main.py
   ```
3. The agents will collaborate to read the image, search the internet, map the dealership, and output a detailed **Vehicle Action Plan** directly in your terminal.
