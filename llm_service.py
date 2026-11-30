import os

def _is_recoverable_groq_error(error):
    """Return True if a Groq API error is model-specific or transient and worth trying another model."""
    msg = str(error).lower()
    if any(token in msg for token in ("401", "invalid_api_key", "invalid api key", "authentication", "unauthorized")):
        return False
    return any(
        token in msg
        for token in (
            "404",
            "model_not_found",
            "does not exist",
            "not found",
            "decommissioned",
            "deprecated",
            "not supported",
            "rate_limit",
            "429",
        )
    )


def _is_groq_chat_model(model_id):
    """Filter out audio, TTS, moderation, guard, and embedding models from Groq model list."""
    lowered = model_id.lower()
    excluded = ("whisper", "orpheus", "tts", "guard", "safeguard", "embed", "moderation", "compound")
    return not any(term in lowered for term in excluded)


def _query_groq(api_key, prompt):
    """Query Groq using current production models with automatic fallback and dynamic model discovery."""
    from groq import Groq

    client = Groq(api_key=api_key.strip())
    messages = [
        {
            "role": "system",
            "content": "You are a concise technical diagnostic assistant for industrial anomaly detection systems.",
        },
        {"role": "user", "content": prompt},
    ]

    # Preferred active models (llama-3.1-8b-instant was retired Aug 2026 in favor of openai/gpt-oss-20b)
    preferred_models = [
        "openai/gpt-oss-20b",
        "openai/gpt-oss-120b",
        "qwen/qwen3.8-27b",
        "meta-llama/llama-4-scout-17b-16e-instruct",
        "llama-3.3-70b-versatile",
    ]

    tried = set()
    last_error = None

    def attempt_models(model_ids):
        nonlocal last_error
        for model_name in model_ids:
            if model_name in tried:
                continue
            tried.add(model_name)
            try:
                response = client.chat.completions.create(
                    model=model_name,
                    messages=messages,
                    max_completion_tokens=1024,
                )
                content = response.choices[0].message.content if response.choices else None
                if content and content.strip():
                    return content
                last_error = Exception(f"Empty response from model {model_name}.")
            except Exception as e:
                last_error = e
                if not _is_recoverable_groq_error(e):
                    raise
        return None

    result = attempt_models(preferred_models)
    if result:
        return result

    # Fallback: dynamically discover available chat models for this API key
    try:
        available = [m.id for m in client.models.list().data if _is_groq_chat_model(m.id)]
        result = attempt_models(available)
        if result:
            return result
    except Exception as e:
        if not last_error:
            last_error = e

    raise last_error if last_error else Exception("Groq models unavailable.")


def get_ai_diagnosis(api_key, context, provider="groq"):
    """
    Hybrid diagnostic service supporting Groq, Gemini, OpenAI, and local Ollama.
    """

    # 1. Prepare common prompt
    logs_str = "\n".join([f"- {l['timestamp']}: {l['log']}" for l in context['logs']]) if context['logs'] else "No operator logs available."
    prompt = f"""Analyze these system anomaly data points:
- CLASSIFICATION: {context['severity']}
- RECONSTRUCTION ERROR: {context['behavior_score']}
- DURATION: {context['duration']} min

OPERATOR LOGS:
{logs_str}

TASK: Provide a brief Root Cause, Reasoning, and Recommended Actions. Keep it under 150 words.
"""

    # 2. Routing Logic
    try:
        if provider == "groq":
            return _query_groq(api_key, prompt)

        elif provider == "gemini":
            import google.generativeai as genai
            genai.configure(api_key=api_key)
            
            # Models found in diagnostic script
            models_to_try = [
                "gemini-2.0-flash",
                "gemini-2.5-flash",
                "gemini-flash-latest",
                "gemini-2.0-flash-lite",
                "gemini-pro-latest",
                "gemini-1.5-flash-latest",
                "gemini-1.5-flash"
            ]
            
            last_error = None
            for model_name in models_to_try:
                try:
                    # The SDK usually handles both 'model-name' and 'models/model-name'
                    model = genai.GenerativeModel(model_name)
                    response = model.generate_content(prompt)
                    return response.text
                except Exception as e:
                    last_error = e
                    error_msg = str(e).lower()
                    if "404" in error_msg or "not found" in error_msg or "not supported" in error_msg:
                        continue 
                    break 
            
            raise last_error if last_error else Exception("Gemini models unavailable.")

        elif provider == "openai":
            from openai import OpenAI
            client = OpenAI(api_key=api_key)
            response = client.chat.completions.create(
                model="gpt-3.5-turbo", # requested by user
                messages=[{"role": "user", "content": prompt}],
                max_tokens=300
            )
            return response.choices[0].message.content

        elif provider == "ollama":
            # Attempt to connect to local Ollama instance
            try:
                import ollama
                response = ollama.chat(
                    model='llama3.2:latest', # requested by user
                    messages=[
                        {'role': 'system', 'content': 'You are a concise technical diagnostic assistant for industrial anomaly detection systems.'},
                        {'role': 'user', 'content': prompt}
                    ]
                )
                return response['message']['content']
            except ImportError:
                return "⚠️ **Ollama library not installed.** Run `pip install ollama` locally."
            except Exception as e:
                return f"⚠️ **Ollama Connection Error**: {str(e)}. Ensure Ollama is running locally and the `llama3.2:latest` model is downloaded (`ollama pull llama3.2`)."

        else:
            return f"❌ **Unknown Provider**: {provider}"

    except Exception as e:
        return f"❌ **AI Service Error ({provider})**: {str(e)}"
