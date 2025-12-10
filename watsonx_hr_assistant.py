"""
IBM Watsonx AI HR Assistant
Enterprise-grade HR assistant using IBM watsonx with generative AI
"""

import os
import json
import requests
from typing import Dict, List, Any, Optional
from datetime import datetime
import logging
import urllib3
from ibm_cloud_sdk_core.authenticators import IAMAuthenticator

# Disable SSL warnings
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class WatsonxHRAssistant:
    """AI HR Assistant powered by IBM watsonx"""
    
    def __init__(self):
        """Initialize Watsonx HR Assistant with hardcoded credentials"""
        # Hardcoded credentials
        api_key = os.getenv('WATSONX_API_KEY')
        self.project_id = os.getenv('WATSONX_PROJECT_ID')

        if not api_key or not self.project_id:
            raise ValueError("Missing required environment variables: WATSONX_API_KEY and WATSONX_PROJECT_ID")
        self.watsonx_url = 'https://us-south.ml.cloud.ibm.com'
        self.version = '2024-03-19'
        
        # Initialize IAM Authenticator (Watson SDK pattern)
        self.authenticator = IAMAuthenticator(api_key)
        
        # Model configuration - Meta Llama 3.2 90B Vision Instruct
        self.model_id = 'meta-llama/llama-3-2-90b-vision-instruct'
        
        # Conversation history for context
        self.conversation_history = []
        self.max_history = 5  # Keep last 5 exchanges
        
        # Load knowledge base
        self.load_knowledge_base()
        
        logger.info("Watsonx HR Assistant initialized successfully")
    
    def _get_token(self):
        """Get authentication token using authenticator"""
        try:
            token = self.authenticator.token_manager.get_token()
            return token
        except Exception as e:
            logger.error(f"Error getting token: {e}")
            return None
    
    def load_knowledge_base(self):
        """Load HR knowledge base from file"""
        try:
            kb_path = os.path.join(os.path.dirname(__file__) or '.', 'HR_Knowledge_AI.txt')
            with open(kb_path, 'r', encoding='utf-8') as f:
                self.knowledge_base = f.read()
            logger.info("Knowledge base loaded successfully")
        except FileNotFoundError:
            logger.warning("HR Knowledge base file not found, using minimal knowledge")
            self.knowledge_base = "HR Assistant knowledge base"
    
    def generate_response(self, user_query: str, context: Optional[Dict] = None) -> Dict[str, Any]:
        """
        Generate AI response using Watsonx with IAM Authenticator
        
        Args:
            user_query: User's question
            context: Optional context (user role, department, etc.)
            
        Returns:
            Response dictionary with answer and metadata
        """
        # Get token from authenticator
        access_token = self._get_token()
        
        if not access_token:
            return {
                'status': 'error',
                'message': 'Unable to authenticate with Watsonx'
            }
        
        # Build prompt with context, knowledge base, and conversation history
        system_prompt = self._build_system_prompt()
        user_context = self._format_context(context) if context else ""
        history_context = self._format_history()
        
        full_prompt = f"""{system_prompt}

{user_context}

{history_context}

User Question: {user_query}

Assistant Response:"""
        
        # Prepare Watsonx API request
        url = f"{self.watsonx_url}/ml/v1/text/generation?version={self.version}"
        
        headers = {
            'Authorization': f'Bearer {access_token}',
            'Content-Type': 'application/json',
            'Accept': 'application/json'
        }
        
        payload = {
            "model_id": self.model_id,
            "input": full_prompt,
            "parameters": {
                "decoding_method": "greedy",  # Faster than sample
                "max_new_tokens": 500,  # Reduced for faster response
                "min_new_tokens": 30,
                "temperature": 0.5,  # Lower for more focused responses
                "top_k": 30,
                "top_p": 0.9,
                "repetition_penalty": 1.1,
                "stop_sequences": ["<|eot_id|>", "User Question:", "\n\n\n"]
            },
            "project_id": self.project_id
        }
        
        try:
            response = requests.post(url, headers=headers, json=payload, timeout=30, verify=False)
            response.raise_for_status()
            result = response.json()
            
            generated_text = result['results'][0]['generated_text'].strip()
            
            # Clean duplicate lines and format properly
            cleaned_text = self._clean_response(generated_text)
            
            # Add to conversation history
            self.conversation_history.append({
                'user': user_query,
                'assistant': cleaned_text
            })
            
            # Keep only last N exchanges
            if len(self.conversation_history) > self.max_history:
                self.conversation_history = self.conversation_history[-self.max_history:]
            
            return {
                'status': 'success',
                'answer': cleaned_text,
                'model': self.model_id,
                'timestamp': datetime.now().isoformat(),
                'tokens_used': result['results'][0].get('generated_token_count', 0)
            }
            
        except Exception as e:
            logger.error(f"Error calling Watsonx API: {e}")
            return {
                'status': 'error',
                'message': f"Error generating response: {str(e)}"
            }
    
    def _build_system_prompt(self) -> str:
        """Build system prompt with HR context"""
        return f"""You are an AI HR Assistant powered by IBM watsonx. You help employees and HR professionals with:
- HR policies and procedures
- Leave requests and benefits information
- Performance reviews and career development
- Onboarding and offboarding processes
- Compliance and legal requirements
- Employee engagement strategies

Guidelines:
1. Provide accurate, helpful, and professional responses
2. Maintain confidentiality and data privacy
3. Be empathetic and supportive
4. Cite relevant policies when applicable
5. Avoid bias based on age, gender, race, religion, or other protected characteristics
6. If unsure, recommend contacting HR directly
7. Format responses clearly with proper structure
8. Do NOT repeat information - provide each point only once
9. Use bullet points or numbered lists for clarity

Knowledge Base:
{self.knowledge_base[:1000]}...

Respond in a clear, professional, and well-formatted manner without repetition."""
    
    def _format_context(self, context: Dict) -> str:
        """Format user context for the prompt"""
        context_str = "User Context:\n"
        if context.get('role'):
            context_str += f"- Role: {context['role']}\n"
        if context.get('department'):
            context_str += f"- Department: {context['department']}\n"
        if context.get('location'):
            context_str += f"- Location: {context['location']}\n"
        return context_str
    
    def _format_history(self) -> str:
        """Format conversation history for context"""
        if not self.conversation_history:
            return ""
        
        history_str = "Previous Conversation:\n"
        for exchange in self.conversation_history[-3:]:  # Last 3 exchanges
            history_str += f"User: {exchange['user'][:100]}...\n"  # Truncate long messages
            history_str += f"Assistant: {exchange['assistant'][:100]}...\n"
        
        return history_str + "\n"
    
    def clear_history(self):
        """Clear conversation history (for new topic)"""
        self.conversation_history = []
        logger.info("Conversation history cleared")
    
    def _clean_response(self, text: str) -> str:
        """Remove duplicate lines and format response properly"""
        if not text:
            return text
        
        # Split into lines
        lines = text.split('\n')
        
        # Remove duplicate consecutive lines
        cleaned_lines = []
        prev_line = None
        
        for line in lines:
            line_stripped = line.strip()
            # Skip if same as previous non-empty line
            if line_stripped and line_stripped != prev_line:
                cleaned_lines.append(line)
                prev_line = line_stripped
            elif not line_stripped:
                # Keep empty lines for spacing
                cleaned_lines.append(line)
                prev_line = None
        
        # Join back and clean up multiple empty lines
        result = '\n'.join(cleaned_lines)
        
        # Replace multiple consecutive newlines with double newline
        import re
        result = re.sub(r'\n{3,}', '\n\n', result)
        
        return result.strip()
    
    def analyze_sentiment(self, text: str) -> Dict[str, Any]:
        """Analyze sentiment of employee feedback"""
        # Use Watsonx for sentiment analysis
        prompt = f"""Analyze the sentiment of the following employee feedback and provide:
1. Overall sentiment (Positive/Neutral/Negative)
2. Confidence score (0-1)
3. Key themes or concerns

Feedback: {text}

Analysis:"""
        
        response = self.generate_response(prompt)
        return response
    
    def predict_attrition_risk(self, employee_data: Dict) -> Dict[str, Any]:
        """Predict employee attrition risk using AI"""
        
        prompt = f"""Based on the following employee data, assess the attrition risk and provide recommendations:

Employee Data:
- Tenure: {employee_data.get('tenure_years', 'N/A')} years
- Performance Rating: {employee_data.get('performance_rating', 'N/A')}
- Engagement Score: {employee_data.get('engagement_score', 'N/A')}
- Last Promotion: {employee_data.get('last_promotion_months', 'N/A')} months ago
- Department: {employee_data.get('department', 'N/A')}

Provide:
1. Attrition Risk Level (Low/Medium/High)
2. Risk Factors
3. Retention Recommendations

Assessment:"""
        
        response = self.generate_response(prompt)
        return response
    
    def generate_policy_summary(self, policy_name: str) -> Dict[str, Any]:
        """Generate summary of HR policy"""
        prompt = f"""Provide a clear, concise summary of the {policy_name} policy including:
1. Key points and requirements
2. Who it applies to
3. Important deadlines or timeframes
4. How to request or apply

Summary:"""
        
        response = self.generate_response(prompt)
        return response
    
    def get_career_recommendations(self, employee_profile: Dict) -> Dict[str, Any]:
        """Generate personalized career development recommendations"""
        prompt = f"""Based on the employee profile, provide personalized career development recommendations:

Profile:
- Current Role: {employee_profile.get('role', 'N/A')}
- Skills: {', '.join(employee_profile.get('skills', []))}
- Experience: {employee_profile.get('experience_years', 'N/A')} years
- Interests: {', '.join(employee_profile.get('interests', []))}
- Performance: {employee_profile.get('performance', 'N/A')}

Provide:
1. Career path suggestions
2. Skills to develop
3. Training recommendations
4. Potential internal opportunities

Recommendations:"""
        
        response = self.generate_response(prompt)
        return response
    
    def chat(self, message: str, user_context: Optional[Dict] = None) -> str:
        """Simple chat interface using Watsonx.ai"""
        result = self.generate_response(message, user_context)
        
        if result['status'] == 'success':
            return result['answer']
        else:
            return f"Error: {result.get('message', 'Unknown error occurred')}"


def main():
    """Main function for testing"""
    print("=" * 70)
    print("IBM Watsonx.ai HR Assistant")
    print("Model: watsonx/meta-llama/llama-3-2-90b-vision-instruct")
    print("=" * 70)
    print()
    
    # Initialize assistant
    assistant = WatsonxHRAssistant()
    
    print("Type your HR questions (or 'quit' to exit)\n")
    
    # Interactive chat loop
    while True:
        user_input = input("You: ").strip()
        
        if user_input.lower() in ['quit', 'exit', 'bye']:
            print("Thank you for using Watsonx HR Assistant. Goodbye!")
            break
        
        if not user_input:
            continue
        
        print("\nAI HR Assistant: ", end="", flush=True)
        response = assistant.chat(user_input)
        print(response)
        print()


if __name__ == "__main__":
    main()
