#!/bin/bash

chainlit run agentic_chatbot.py --port "${PORT:-10000}" --host 0.0.0.0
