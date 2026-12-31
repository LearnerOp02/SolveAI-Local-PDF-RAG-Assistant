"""
The connection to Ollama, with a time limit.

Without one, a model that stops responding leaves a question waiting for
ever. The limit applies to each wait for data, so a long answer that keeps
arriving is not cut off.
"""

import ollama

from config import OLLAMA_TIMEOUT

# Reads OLLAMA_HOST like the ollama module does.
client = ollama.Client(timeout=OLLAMA_TIMEOUT)

chat = client.chat
embed = client.embed
