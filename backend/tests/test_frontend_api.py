#!/usr/bin/env python3
"""
Test script to simulate the frontend API calls as the browser would send them,
but using FastAPI's TestClient so it runs without an external server.
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# Load environment variables first
from dotenv import load_dotenv
load_dotenv()

from fastapi.testclient import TestClient
from app import app as fastapi_app
import json

def test_frontend_api_workflow():
    """Test the exact API calls that the frontend makes"""

    client = TestClient(fastapi_app)

    print("🧪 Testing frontend API workflow...")
    
    # Step 1: First approval request (simulating "approve TICKET-0115")
    print("\n1️⃣ Sending first approval request...")
    
    payload1 = {
        "message": "approve TICKET-0115",
        "user": "user"
    }
    
    print(f"📤 Payload 1: {json.dumps(payload1, indent=2)}")
    
    response1 = client.post("/api/chat", json=payload1)
    
    if response1.status_code != 200:
        print(f"❌ Request failed: {response1.status_code} - {response1.text}")
        return
    
    data1 = response1.json()
    print(f"📝 Response 1: {data1.get('response', 'No response')}")
    print(f"🔍 Type: {data1.get('type')}")
    print(f"🔍 Has conversation_context: {bool(data1.get('conversation_context'))}")
    
    if data1.get('conversation_context'):
        print(f"🔍 Context keys: {list(data1['conversation_context'].keys())}")
        print(f"🔍 Next expected: {data1['conversation_context'].get('next_expected')}")
        print(f"🔍 Review action type: {data1['conversation_context'].get('review_action_type')}")
        print(f"🔍 Ticket ID: {data1['conversation_context'].get('ticket_id')}")
    
    # Step 2: Second request with incomplete info (simulating user response)
    print(f"\n2️⃣ Sending second request with context...")
    
    payload2 = {
        "message": "I fixed some bugs in the database",
        "user": "user"
    }
    
    # Add conversation_context if we got it from the first response
    if data1.get('conversation_context'):
        payload2['conversation_context'] = data1['conversation_context']
        print("✅ Added conversation_context to payload")
    else:
        print("❌ No conversation_context to add")
    
    print(f"📤 Payload 2: {json.dumps(payload2, indent=2)}")
    
    response2 = client.post("/api/chat", json=payload2)
    
    if response2.status_code != 200:
        print(f"❌ Request failed: {response2.status_code} - {response2.text}")
        return
    
    data2 = response2.json()
    print(f"📝 Response 2: {data2.get('response', 'No response')}")
    print(f"🔍 Type: {data2.get('type')}")
    print(f"🔍 Has conversation_context: {bool(data2.get('conversation_context'))}")
    
    if data2.get('conversation_context'):
        print(f"🔍 Context keys: {list(data2['conversation_context'].keys())}")
        print(f"🔍 Next expected: {data2['conversation_context'].get('next_expected')}")
    
    # Step 3: Check what happens if we send a third message
    print(f"\n3️⃣ Sending third request...")
    
    payload3 = {
        "message": "Because it was causing conflicts and updated the schema",
        "user": "user"
    }
    
    # Add conversation_context if we got it from the second response
    if data2.get('conversation_context'):
        payload3['conversation_context'] = data2['conversation_context']
        print("✅ Added conversation_context to payload")
    else:
        print("❌ No conversation_context to add")
    
    response3 = client.post("/api/chat", json=payload3)
    
    if response3.status_code != 200:
        print(f"❌ Request failed: {response3.status_code} - {response3.text}")
        return
    
    data3 = response3.json()
    print(f"📝 Response 3: {data3.get('response', 'No response')}")
    print(f"🔍 Type: {data3.get('type')}")
    print(f"🔍 Has conversation_context: {bool(data3.get('conversation_context'))}")
    
    print("\n🎯 API Test completed!")

if __name__ == "__main__":
    test_frontend_api_workflow()
