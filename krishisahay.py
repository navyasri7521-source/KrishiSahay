import streamlit as st
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from google import genai  # correct new SDK

# =====================================
# 🔑 SET YOUR GOOGLE AI STUDIO API KEY
# =====================================
GEMINI_API_KEY = "AIzaSyA-uAfdwXp3DgqX22MTZm_eeXqnQdsJhTQ"  # <-- replace with your key

# Create Gemini client
client = genai.Client(api_key=GEMINI_API_KEY)

# =====================================
# 🤖 Gemini function
# =====================================
def ask_gemini(prompt):
    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt
    )
    return response.text

# =====================================
# 🌾 Sample Kisan Knowledge Base (Offline)
# =====================================
kcc_data = [
    ("How to control aphids in mustard?",
     "Spray neem oil 5ml per liter or imidacloprid as recommended by agriculture officer."),
    
    ("How to treat blight in potato?",
     "Use Mancozeb fungicide 2g per liter at 7-day intervals."),
    
    ("Fertilizer for wheat during flowering?",
     "Apply urea 45 kg per acre during flowering stage."),
    
    ("How to apply for PM Kisan scheme?",
     "Visit nearest CSC center or apply online at pmkisan.gov.in with Aadhaar card."),
    
    ("How to prevent fruit borer in brinjal?",
     "Use pheromone traps and spray spinosad insecticide.")
]

# =====================================
# 🔍 Create Embeddings (FAISS Setup)
# =====================================
embed_model = SentenceTransformer("all-MiniLM-L6-v2")

questions = [item[0] for item in kcc_data]
answers = [item[1] for item in kcc_data]

embeddings = embed_model.encode(questions)

dimension = embeddings.shape[1]
index = faiss.IndexFlatL2(dimension)
index.add(np.array(embeddings))

# =====================================
# 🌐 Streamlit UI
# =====================================
st.set_page_config(page_title="KrishiSahay 🌾", layout="wide")

st.title("🌾 KrishiSahay – AI Agricultural Assistant")
st.write("Ask your farming-related questions (crops, pests, fertilizers, schemes).")

user_query = st.text_area("Enter your agriculture question:")

mode = st.radio(
    "Select Mode:",
    ["Offline Mode (FAISS)", "Online Mode (Gemini AI)"]
)

# =====================================
# 🚀 On Button Click
# =====================================
if st.button("Get Answer"):

    if user_query.strip() == "":
        st.warning("Please enter your question.")
    else:

        with st.spinner("Processing..."):

            # 🔹 Embed query
            query_embedding = embed_model.encode([user_query])

            # 🔹 FAISS search
            distances, indices = index.search(np.array(query_embedding), k=2)
            retrieved_answers = [answers[i] for i in indices[0]]

            # 📘 Offline Answer
            st.subheader("📘 Offline Answer (Knowledge Base)")
            for ans in retrieved_answers:
                st.write("• " + ans)

            # 🤖 Online Gemini Answer
            if mode == "Online Mode (Gemini AI)":
                context = "\n".join(retrieved_answers)
                prompt = f"""
You are an expert agricultural assistant for Indian farmers.

Use this context:
{context}

Now answer this farmer query clearly and practically:
{user_query}

Provide:
1. Explanation
2. Step-by-step solution
3. Preventive measures
"""
                try:
                    ai_answer = ask_gemini(prompt)
                    st.subheader("🤖 Online AI Answer (Gemini)")
                    st.write(ai_answer)
                except Exception as e:
                    st.error(f"Error connecting to Gemini AI: {e}")





