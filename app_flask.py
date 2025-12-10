"""
Flask API + Gradio UI for IBM Watsonx HR Assistant
Combines REST API endpoints with Gradio interface for Hugging Face Spaces
"""

from flask import Flask, request, jsonify
from flask_cors import CORS
import gradio as gr
import logging
from watsonx_hr_assistant import WatsonxHRAssistant
import threading

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Initialize Flask app
app = Flask(__name__)
CORS(app)

# Initialize Watsonx HR Assistant
assistant = None

def initialize_assistant():
    """Initialize the Watsonx HR Assistant"""
    global assistant
    try:
        assistant = WatsonxHRAssistant()
        logger.info("Watsonx HR Assistant initialized successfully")
        return True
    except Exception as e:
        logger.error(f"Failed to initialize assistant: {e}")
        return False

# Initialize on startup
initialize_assistant()


# ============= Flask API Endpoints =============

@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'service': 'Watsonx.ai HR Assistant API',
        'watsonx_configured': assistant is not None,
        'model': 'meta-llama/llama-3-2-90b-vision-instruct'
    }), 200


@app.route('/api/chat', methods=['POST'])
def chat():
    """Chat endpoint for HR queries"""
    if not assistant:
        return jsonify({
            'status': 'error',
            'message': 'Assistant not initialized'
        }), 503
    
    try:
        data = request.get_json()
        message = data.get('message', '')
        
        if not message:
            return jsonify({
                'status': 'error',
                'message': 'Message is required'
            }), 400
        
        result = assistant.generate_response(message)
        return jsonify(result), 200
        
    except Exception as e:
        logger.error(f"Error in chat endpoint: {e}")
        return jsonify({
            'status': 'error',
            'message': str(e)
        }), 500


@app.route('/api/policy-summary', methods=['POST'])
def policy_summary():
    """Get policy summary"""
    if not assistant:
        return jsonify({
            'status': 'error',
            'message': 'Assistant not initialized'
        }), 503
    
    try:
        data = request.get_json()
        policy_name = data.get('policy_name', '')
        
        if not policy_name:
            return jsonify({
                'status': 'error',
                'message': 'policy_name is required'
            }), 400
        
        result = assistant.generate_policy_summary(policy_name)
        return jsonify(result), 200
        
    except Exception as e:
        logger.error(f"Error in policy summary endpoint: {e}")
        return jsonify({
            'status': 'error',
            'message': str(e)
        }), 500


@app.route('/api/sentiment-analysis', methods=['POST'])
def sentiment_analysis():
    """Analyze sentiment of feedback"""
    if not assistant:
        return jsonify({
            'status': 'error',
            'message': 'Assistant not initialized'
        }), 503
    
    try:
        data = request.get_json()
        text = data.get('text', '')
        
        if not text:
            return jsonify({
                'status': 'error',
                'message': 'text is required'
            }), 400
        
        result = assistant.analyze_sentiment(text)
        return jsonify(result), 200
        
    except Exception as e:
        logger.error(f"Error in sentiment analysis endpoint: {e}")
        return jsonify({
            'status': 'error',
            'message': str(e)
        }), 500


@app.route('/api/config', methods=['GET'])
def get_config():
    """Get API configuration"""
    return jsonify({
        'service': 'Watsonx.ai HR Assistant',
        'version': '1.0.0',
        'model': 'meta-llama/llama-3-2-90b-vision-instruct',
        'endpoints': [
            '/health',
            '/api/chat',
            '/api/policy-summary',
            '/api/sentiment-analysis',
            '/api/config'
        ]
    }), 200


# ============= Gradio UI Functions =============

def chat_with_assistant(message, history):
    """Chat interface for Gradio"""
    if not assistant:
        return "❌ Assistant not initialized. Please check your API credentials."
    
    try:
        result = assistant.generate_response(message)
        if result['status'] == 'success':
            return result['answer']
        else:
            return f"❌ Error: {result.get('message', 'Unknown error occurred')}"
    except Exception as e:
        return f"❌ Error processing request: {str(e)}"


def get_policy_summary(policy_name):
    """Get summary of HR policy"""
    if not assistant:
        return "❌ Assistant not initialized."
    
    try:
        result = assistant.generate_policy_summary(policy_name)
        if result['status'] == 'success':
            return result['answer']
        else:
            return f"❌ Error: {result.get('message', 'Unknown error')}"
    except Exception as e:
        return f"❌ Error: {str(e)}"


def analyze_feedback(text):
    """Analyze employee feedback sentiment"""
    if not assistant:
        return "❌ Assistant not initialized."
    
    try:
        result = assistant.analyze_sentiment(text)
        if result['status'] == 'success':
            return result['answer']
        else:
            return f"❌ Error: {result.get('message', 'Unknown error')}"
    except Exception as e:
        return f"❌ Error: {str(e)}"


# ============= Gradio Interface =============

with gr.Blocks(title="AI HR Assistant") as gradio_interface:
    gr.Markdown("""
    # 🤖 AI HR Assistant
    ### Powered by IBM Watsonx.ai - Meta Llama 3.2 90B Vision
    Your 24/7 HR Support with REST API
    """)
    
    # API Info
    with gr.Accordion("🔌 API Endpoints", open=False):
        gr.Markdown("""
        ### Available REST API Endpoints:
        
        **Base URL**: `https://your-space-name.hf.space` (or localhost:7860)
        
        - **GET** `/health` - Health check
        - **POST** `/api/chat` - Send chat message
          ```json
          {"message": "What is the leave policy?"}
          ```
        - **POST** `/api/policy-summary` - Get policy summary
          ```json
          {"policy_name": "Leave Policy"}
          ```
        - **POST** `/api/sentiment-analysis` - Analyze sentiment
          ```json
          {"text": "Employee feedback text"}
          ```
        - **GET** `/api/config` - Get API configuration
        """)
    
    # Main Chat Interface
    with gr.Tab("💬 Chat"):
        gr.Markdown("""
        ### Ask me anything about:
        - Leave policies and time off
        - Benefits and compensation
        - Career development opportunities
        - Performance reviews
        - Company policies and procedures
        """)
        
        chatbot = gr.Chatbot(label="HR Assistant Chat")
        msg = gr.Textbox(label="Your Question", placeholder="Type your HR question here...", lines=2)
        
        with gr.Row():
            submit_btn = gr.Button("Send", variant="primary")
            clear_btn = gr.Button("Clear Chat")
        
        # Quick Action Buttons
        gr.Markdown("### Quick Actions")
        with gr.Row():
            leave_btn = gr.Button("📅 Leave Policy")
            benefits_btn = gr.Button("💼 My Benefits")
            career_btn = gr.Button("📊 Career Growth")
        
        with gr.Row():
            review_btn = gr.Button("⭐ Performance Review")
            profile_btn = gr.Button("👤 Update Profile")
            issue_btn = gr.Button("⚠️ Report Issue")
        
        # Chat functionality
        def respond(message, chat_history):
            bot_response = chat_with_assistant(message, chat_history)
            chat_history = chat_history + [[message, bot_response]]
            return "", chat_history
        
        msg.submit(respond, [msg, chatbot], [msg, chatbot])
        submit_btn.click(respond, [msg, chatbot], [msg, chatbot])
        clear_btn.click(lambda: None, None, chatbot, queue=False)
        
        # Quick action handlers
        leave_btn.click(lambda: "What is the leave policy?", None, msg)
        benefits_btn.click(lambda: "What are my benefits?", None, msg)
        career_btn.click(lambda: "What career development opportunities are available?", None, msg)
        review_btn.click(lambda: "How does the performance review process work?", None, msg)
        profile_btn.click(lambda: "How do I update my personal information?", None, msg)
        issue_btn.click(lambda: "How do I report a workplace issue?", None, msg)
    
    # Policy Summary Tab
    with gr.Tab("📋 Policy Summary"):
        gr.Markdown("### Get Quick Policy Summaries")
        
        policy_input = gr.Textbox(
            label="Policy Name",
            placeholder="e.g., Leave Policy, Benefits Policy, Remote Work Policy"
        )
        policy_btn = gr.Button("Get Summary", variant="primary")
        policy_output = gr.Textbox(label="Policy Summary", lines=10)
        
        policy_btn.click(get_policy_summary, inputs=policy_input, outputs=policy_output)
    
    # Sentiment Analysis Tab
    with gr.Tab("📊 Feedback Analysis"):
        gr.Markdown("### Analyze Employee Feedback Sentiment")
        
        feedback_input = gr.Textbox(
            label="Employee Feedback",
            placeholder="Paste employee feedback or survey response here...",
            lines=5
        )
        analyze_btn = gr.Button("Analyze Sentiment", variant="primary")
        sentiment_output = gr.Textbox(label="Sentiment Analysis", lines=8)
        
        analyze_btn.click(analyze_feedback, inputs=feedback_input, outputs=sentiment_output)
    
    # About Tab
    with gr.Tab("ℹ️ About"):
        gr.Markdown("""
        ## About AI HR Assistant
        
        This AI-powered HR assistant helps employees and HR professionals with:
        
        ### ✨ Key Features
        - **24/7 Availability**: Get instant answers anytime
        - **Policy Information**: Access to company policies and procedures
        - **Career Guidance**: Personalized career development recommendations
        - **Sentiment Analysis**: Understand employee feedback
        - **REST API**: Integrate with your applications
        
        ### 🔧 Technology Stack
        - **AI Model**: Meta Llama 3.2 90B Vision Instruct
        - **Platform**: IBM Watsonx.ai
        - **Framework**: Gradio + Flask
        - **API**: RESTful endpoints
        
        ### 🔒 Privacy & Security
        - This AI assistant provides general information
        - For specific HR matters, contact your HR representative
        
        ---
        
        **Powered by IBM Watsonx.ai**  
        Model: Meta Llama 3.2 90B Vision Instruct (90 billion parameters)
        """)
    
    gr.Markdown("""
    ---
    ⚠️ **Disclaimer**: This AI assistant provides general information. For specific HR inquiries, please contact your HR representative.
    
    © 2025 AI HR Assistant - Powered by IBM Watsonx.ai
    """)


# Launch configuration
if __name__ == "__main__":
    # Launch Gradio interface (Gradio 3.x doesn't support mounting to Flask)
    # API endpoints are separate - use gradio_interface for UI
    gradio_interface.launch(
        server_name="0.0.0.0",
        server_port=7860,
        show_error=True
    )
