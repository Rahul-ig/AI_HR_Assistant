---
title: AI HR Assistant
emoji: 🤖
colorFrom: blue
colorTo: purple
sdk: gradio
sdk_version: 3.50.2
app_file: app_flask.py
pinned: false
license: apache-2.0
---

# AI HR Assistant

An intelligent HR assistant powered by IBM Watsonx.ai using Meta Llama 3.2 90B Vision Instruct model.

## Features

- **💬 Interactive Chat**: Ask HR-related questions and get instant answers
- **📋 Policy Summaries**: Get quick summaries of company policies
- **📊 Sentiment Analysis**: Analyze employee feedback sentiment
- **🔌 REST API**: Full REST API for integration with other applications

## REST API Endpoints

**Base URL**: `https://your-space-name.hf.space`

- `GET /health` - Health check
- `POST /api/chat` - Chat with HR assistant
- `POST /api/policy-summary` - Get policy summaries
- `POST /api/sentiment-analysis` - Analyze feedback sentiment
- `GET /api/config` - Get API configuration

## Technology Stack

- **AI Model**: Meta Llama 3.2 90B Vision Instruct (90B parameters)
- **Platform**: IBM Watsonx.ai
- **Framework**: Gradio + Flask
- **Language**: Python 3.10+

## Usage

### Web Interface
Simply use the Gradio interface at the root URL.

### REST API Examples

**Chat:**
```bash
curl -X POST https://your-space-name.hf.space/api/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "What is the leave policy?"}'
```

**Policy Summary:**
```bash
curl -X POST https://your-space-name.hf.space/api/policy-summary \
  -H "Content-Type: application/json" \
  -d '{"policy_name": "Leave Policy"}'
```

**Sentiment Analysis:**
```bash
curl -X POST https://your-space-name.hf.space/api/sentiment-analysis \
  -H "Content-Type: application/json" \
  -d '{"text": "I really enjoy working here!"}'
```

## Configuration

Set the following secrets in Hugging Face Space settings:
- `WATSONX_API_KEY` - Your IBM Watsonx API key
- `WATSONX_PROJECT_ID` - Your Watsonx project ID

## Disclaimer

This AI assistant provides general information. For specific HR inquiries, please contact your HR representative.
