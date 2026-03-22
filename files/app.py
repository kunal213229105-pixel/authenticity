"""
Academic Authenticity Validator - Flask Backend
Run: python app.py
Requires: pip install flask anthropic flask-cors python-dotenv
"""
# python app.py
# pip install flask anthropic flask-cors python-dotenv

import os
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import anthropic
from dotenv import load_dotenv

load_dotenv()

app = Flask(__name__, static_folder="static")
CORS(app)

client = anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))


SYSTEM_PROMPT = """You are an expert Academic Authenticity Validator specializing in AI-generation detection.

Analyze the given academic text and return ONLY a valid JSON object with this exact structure:
{
  "score": <integer 0-100, where 100 = definitely human-written, 0 = almost certainly AI-generated>,
  "riskLevel": "<Low | Medium | High>",
  "findings": [<3-5 bullet point strings explaining your reasoning, using probabilistic language>],
  "suspiciousSegments": [<0-3 short quoted excerpts from the text that seem AI-generated, or empty array if none>],
  "suggestions": [<3-4 actionable suggestions to make the writing feel more authentically human>]
}

Scoring guide:
- 75-100 → Low risk (likely human-written)
- 40-74  → Medium risk (uncertain, mixed signals)
- 0-39   → High risk (strong AI-generation signals)

Look for:
- Overly balanced or formulaic argument structure
- Vague generalisations without specific examples
- Unnatural coherence or predictability
- Absence of personal voice or unique insights
- Textbook-like or templated phrasing

Use probabilistic, cautious language. Never make definitive accusations.
Return ONLY the JSON object — no preamble, no markdown fences."""


@app.route("/")
def index():
    """Serve the frontend HTML."""
    return send_from_directory("static", "index.html")


@app.route("/check", methods=["POST"])
def check():
    """
    POST /check
    Body: { "text": "<academic text>" }
    Returns: { "score": int, "riskLevel": str, "findings": [], "suspiciousSegments": [], "suggestions": [] }
    """
    data = request.get_json(silent=True)
    if not data or "text" not in data:
        return jsonify({"error": "Missing 'text' field in request body."}), 400

    text = data["text"].strip()
    if len(text) < 100:
        return jsonify({"error": "Text must be at least 100 characters."}), 400

    # Truncate to ~4000 chars to stay within token limits
    truncated = text[:4000]

    try:
        response = client.messages.create(
            model="claude-sonnet-4-20250514",
            max_tokens=1000,
            system=SYSTEM_PROMPT,
            messages=[
                {
                    "role": "user",
                    "content": f'Analyze this academic text:\n\n"""\n{truncated}\n"""'
                }
            ]
        )

        raw = response.content[0].text.strip()
        # Strip any accidental markdown fences
        raw = raw.replace("```json", "").replace("```", "").strip()

        import json
        result = json.loads(raw)
        return jsonify(result)

    except json.JSONDecodeError:
        return jsonify({"error": "Failed to parse AI response. Please try again."}), 500
    except anthropic.APIError as e:
        return jsonify({"error": f"Claude API error: {str(e)}"}), 502
    except Exception as e:
        return jsonify({"error": f"Unexpected error: {str(e)}"}), 500


if __name__ == "__main__":
    if not os.getenv("ANTHROPIC_API_KEY"):
        print("⚠️  Warning: ANTHROPIC_API_KEY not set. Create a .env file with your key.")
    print("🚀 Starting Authenticity Validator on http://localhost:5000")
    app.run(debug=True, port=5000)
