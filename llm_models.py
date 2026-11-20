from dotenv import load_dotenv

load_dotenv()
#---------Mistral-------------
from langchain_mistralai import ChatMistralAI
model = ChatMistralAI(model="mistral-small-2603")
response = model.invoke("hello")
print(response.content)

#-------------Groq-------------
from langchain_groq import ChatGroq # sugesstion
model = ChatGroq(model="openai/gpt-oss-120b", max_tokens=300)
response = model.invoke("what is artificial Intelligence?")
print(response.content)

#-------------Gemini-------------
#https://ai.google.dev/gemini-api/docs/models
from langchain.chat_models import init_chat_model
model = init_chat_model("google_genai:gemini-3.5-flash-lite")
#model = init_chat_model("google_genai:gemini-3.1-flash-lite")
response = model.invoke("give me paragraph on deep learning")
print(response.content[0]["text"])

#-------------HuggingFace-------------
#https://docs.langchain.com/oss/python/langchain/models
#https://huggingface.co/deepseek-ai/DeepSeek-R1
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
hf_llm = HuggingFaceEndpoint(repo_id="deepseek-ai/DeepSeek-R1")
model = ChatHuggingFace(llm=hf_llm)
response = model.invoke("write a 6 line poem on data science")
print(response.content)
