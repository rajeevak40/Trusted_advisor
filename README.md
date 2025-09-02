# Mindful AI Companion

## Problem Statement
The shortage of mental health clinicians and the high demand for services create a significant gap in care. Existing apps are often too unstructured and risky (like open-ended generative AI chatbots) or too rigid and unengaging (like simple rules-based apps), failing to provide both safety and a genuinely helpful, empathetic experience.

## Project Goal
To develop a mental wellness app that combines the safety of evidence-based therapeutic techniques with the engaging nature of a conversational AI. The app will use a hybrid AI model: a clinically validated, rules-based engine for core therapeutic content and a limited, carefully controlled generative AI for small talk and empathetic listening. This ensures the app is both safe and effective.

## Target Audience
Individuals with mild to moderate mental health concerns, such as stress, anxiety, or low mood, who are looking for an accessible, on-demand tool for self-management and support. This includes people who may not be ready for or have access to traditional therapy.

## Project Details
* **Project Name:** langgraph-trusted-advisor
* **Version:** 0.1.0
* **Python Version:** $\ge$3.13

---

## Dependencies
* ipykernel$\ge$6.30.1
* langchain-openai$\ge$0.3.32
* langchain[anthropic]$\ge$0.3.27
* langgraph$\ge$0.6.6
* pydantic$\ge$2.11.7
* python-dotenv$\ge$1.1.1

---

## Main Features
* **Dynamic Query Classification:** Classifies user queries into categories such as general, code, maths, and psychology.
* **Specialized Agents:** Provides tailored responses using agents like Generalist Advisor, Software Coder, Mathematician, and Psychologist.
* **Interactive Chatbot:** Engages users in a conversational manner with empathetic and actionable advice.
* **Graph-Based Workflow:** Utilizes **langgraph** to manage state and route queries dynamically.

---

## How to Run
1. Ensure all dependencies are installed.
2. Set up the **.env** file with the following variables:
    * Model_Name
    * BASE_URL
    * API_KEY
3. Run the application.# Trusted_advisor
