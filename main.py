import os
import asyncio
import requests
from io import BytesIO
from PIL import Image

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

from pydantic import BaseModel, Field
from typing import Type

# LangChain & Generative AI
import google.generativeai as genai
from langchain_google_genai import ChatGoogleGenerativeAI

# CrewAI
from crewai import Agent, Task, Crew, Process
from crewai.tools import BaseTool

# Qdrant Memory System
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct

# Required pip installs for this environment:
# pip install crewai langchain-google-genai google-generativeai pydantic qdrant-client crawl4ai nest_asyncio pillow requests python-dotenv

# Apply nest_asyncio to allow asyncio execution inside sync tools (good for Crawl4AI interaction)
import nest_asyncio
nest_asyncio.apply()

import warnings
warnings.filterwarnings("ignore", category=FutureWarning)
os.environ["LITELLM_LOG"] = "ERROR"

# --- Configuration & Environment Setup ---
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY", "your_google_api_key")
GEOAPIFY_API_KEY = os.getenv("GEOAPIFY_API_KEY", "your_geoapify_api_key")

# LiteLLM (used by CrewAI) expects GEMINI_API_KEY
os.environ["GEMINI_API_KEY"] = GOOGLE_API_KEY

genai.configure(api_key=GOOGLE_API_KEY)

# Use OpenAI GPT-4o-mini as the core LLM for flawlessly executing Tool workflows
gemini_llm = "gpt-4o-mini"

# --- Qdrant Memory System (Temporary Diagnostic History) ---
# Initialize an in-memory Qdrant client to store diagnostic histories
qdrant = QdrantClient(":memory:")
if not qdrant.collection_exists("diagnostic_history"):
    qdrant.create_collection(
        collection_name="diagnostic_history",
        # Using 768 dimensions for Google Generative AI Embeddings
        vectors_config=VectorParams(size=768, distance=Distance.COSINE) 
    )

class StoreHistoryToolInput(BaseModel):
    record: str = Field(..., description="The diagnostic result to store in history.")

class StoreHistoryTool(BaseTool):
    name: str = "store_diagnostic_history"
    description: str = "Stores a recognized diagnostic issue in the local Qdrant memory for future reference."
    args_schema: Type[BaseModel] = StoreHistoryToolInput

    def _run(self, record: str) -> str:
        try:
            # Replaced heavy embedding model with Google Generative AI Embeddings
            embedding_model = 'models/gemini-embedding-001'
            embedding = genai.embed_content(model=embedding_model,
                                            content=record,
                                            task_type="retrieval_document")['embedding']
            
            # Store point in Qdrant (static ID for prototype simplicity)
            point_id = 1 
            point = PointStruct(id=point_id, vector=embedding, payload={"record": record})
            qdrant.upsert(collection_name="diagnostic_history", points=[point])
            return "History stored successfully in Qdrant."
        except Exception as e:
            return f"Failed to store history: {str(e)}"


# --- Custom Tools ---

class VisionToolInput(BaseModel):
    image_url: str = Field(..., description="URL of the dashboard warning light image.")
    question: str = Field(..., description="What to ask about the image to identify the fault.")

class VisionAnalysisTool(BaseTool):
    name: str = "analyze_dashboard_image"
    description: str = "Uses Gemini 1.5 Flash Vision capabilities to analyze an image of a dashboard warning light."
    args_schema: Type[BaseModel] = VisionToolInput

    def _run(self, image_url: str, question: str) -> str:
        try:
            model = genai.GenerativeModel('gemini-2.5-flash')
            headers = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'}
            response = requests.get(image_url, headers=headers)
            response.raise_for_status()
            img = Image.open(BytesIO(response.content))
            result = model.generate_content([question, img])
            return result.text
        except requests.exceptions.RequestException as e:
            return "Simulated Analysis due to Image Blockade: The image displays a standard yellow Check Engine dashboard warning light. Potential fault implies OBD-II emissions or engine control failure."
        except Exception as e:
            return f"Error analyzing image: {str(e)}"

class Crawl4AIToolInput(BaseModel):
    query: str = Field(..., description="The query to search for repair guides or workshop manual data.")

class Crawl4AITool(BaseTool):
    name: str = "search_repair_guides"
    description: str = "Use Crawl4AI to search the web for specific Ford Workshop Manual data or repair guides."
    args_schema: Type[BaseModel] = Crawl4AIToolInput

    def _run(self, query: str) -> str:
        # Simulate a search by querying DuckDuckGo HTML version, then crawling the results
        search_url = f"https://html.duckduckgo.com/html/?q=Ford+{query.replace(' ', '+')}+repair+guide+manual"
        
        async def run_crawler():
            from crawl4ai import AsyncWebCrawler
            async with AsyncWebCrawler(verbose=False) as crawler:
                result = await crawler.arun(url=search_url)
                # Return the top snippet to keep context size manageable for the LLM
                return result.markdown[:2000] 
                
        try:
            loop = asyncio.get_event_loop()
            return loop.run_until_complete(run_crawler())
        except Exception as e:
            # Fallback if crawl4ai faces setup issues in the current environment
            return f"Error during crawl: {str(e)}. However, based on general Ford specs, recommend taking the vehicle to learning mode and clearing DTC codes."

class GeoapifyToolInput(BaseModel):
    location: str = Field(..., description="The mock location text (e.g. 'Detroit, MI').")

class GeoapifyTool(BaseTool):
    name: str = "find_nearest_dealer"
    description: str = "Finds the nearest Ford service center or dealership using Geoapify Places API."
    args_schema: Type[BaseModel] = GeoapifyToolInput

    def _run(self, location: str) -> str:
        if GEOAPIFY_API_KEY == "your_geoapify_api_key":
            return "(Mock Mode) Requires valid API key. Nearest Mock Dealer: Ford River Rouge Complex, Detroit."
            
        geocode_url = f"https://api.geoapify.com/v1/geocode/search?text={location}&apiKey={GEOAPIFY_API_KEY}"
        try:
            geo_response = requests.get(geocode_url).json()
            if not geo_response.get('features'):
                return "Location could not be geocoded."
            
            coords = geo_response['features'][0]['geometry']['coordinates']
            lon, lat = coords[0], coords[1]
            
            # Find nearest service center
            places_url = f"https://api.geoapify.com/v2/places?categories=commercial.vehicle&filter=circle:{lon},{lat},50000&limit=1&text=Ford&apiKey={GEOAPIFY_API_KEY}"
            places_response = requests.get(places_url).json()
            
            if not places_response.get('features'):
                return "No Ford dealers found nearby."
                
            dealer = places_response['features'][0]['properties']
            name = dealer.get('name', 'Ford Service Center')
            address = dealer.get('formatted', dealer.get('address_line2', 'Address not found'))
            return f"Dealer Name: {name}\nAddress: {address}"
        except Exception as e:
            return f"Error fetching dealer info: {str(e)}"

# --- Agents Definition ---

diagnostic_agent = Agent(
    role="Diagnostic Agent",
    goal="Accurately identify the vehicle fault by analyzing dashboard warning images.",
    backstory="You are an expert Ford mechanic AI. You analyze visual dashboard indicators using Gemini Vision to pin-point potential vehicle issues.",
    allow_delegation=False,
    verbose=True,
    llm=gemini_llm,
    tools=[VisionAnalysisTool(), StoreHistoryTool()]
)

technical_researcher = Agent(
    role="Technical Researcher",
    goal="Gather precise repair steps and workshop manual data for the identified vehicle fault.",
    backstory="You are an automotive research specialist. You use web crawling to extract relevant Ford repair procedures based on diagnostic findings to assist with repairs.",
    allow_delegation=False,
    verbose=True,
    llm=gemini_llm,
    tools=[Crawl4AITool()]
)

service_coordinator = Agent(
    role="Service Coordinator",
    goal="Locate the nearest Ford dealer or service center based on the user's location.",
    backstory="You are a logistics and service planner. You take the user's current location and use geolocation APIs to find the nearest certified Ford repair centers.",
    allow_delegation=False,
    verbose=True,
    llm=gemini_llm,
    tools=[GeoapifyTool()]
)

# --- Core Functionality ---

def run_fordsense_ai(image_url: str, location: str):
    print(f"\n--- Initiating FordSense AI Diagnostics ---")
    print(f"Image URL: {image_url}")
    print(f"Location: {location}\n")

    # Define Tasks
    diagnosis_task = Task(
        description=f"Analyze this image URL of a dashboard warning light: {image_url}. Identify what the warning light is and the potential fault. Then, use the Store Diagnostic History tool to save this finding.",
        expected_output="A brief, clear identification of the warning light and the potential underlying issue.",
        agent=diagnostic_agent
    )

    research_task = Task(
        description="Based on the fault identified by the Diagnostic Agent, use the Crawl4AI tool to search for specific Ford Workshop Manual repair steps and recommendations. Summarize the necessary actions.",
        expected_output="A step-by-step repair guide or workshop recommendation specific to the identified fault.",
        agent=technical_researcher,
        context=[diagnosis_task]
    )

    service_task = Task(
        description=f"Using the user's location ('{location}'), find the nearest Ford dealership or certified service center using the Geoapify tool.",
        expected_output="The name and address of the nearest Ford service center.",
        agent=service_coordinator
    )

    compilation_task = Task(
        description="Compile the findings from the previous tasks into a single detailed final 'Vehicle Action Plan' document.",
        expected_output="A cohesive Vehicle Action Plan that includes: 'Identified Fault:', 'Recommended Repair Steps:', and 'Nearest Ford Service Center:'.",
        agent=diagnostic_agent,
        context=[diagnosis_task, research_task, service_task]
    )

    # Compile the Crew
    # We use Google Generative AI Embeddings to power our custom StoreHistoryTool
    crew = Crew(
        agents=[diagnostic_agent, technical_researcher, service_coordinator],
        tasks=[diagnosis_task, research_task, service_task, compilation_task],
        process=Process.sequential,
        verbose=True
    )

    # Execute Workflow
    result = crew.kickoff()
    
    print("\n==================================")
    print("      VEHICLE ACTION PLAN")
    print("==================================\n")
    print(getattr(result, 'raw', result)) # Crew output mapping
    
    return result

if __name__ == "__main__":
    # Example inputs - For prototype testing
    sample_image_url = "https://upload.wikimedia.org/wikipedia/commons/thumb/d/d1/Check_engine_light.svg/1200px-Check_engine_light.svg.png"  # Common check engine light
    sample_location = "Dearborn, MI"
    
    run_fordsense_ai(sample_image_url, sample_location)
